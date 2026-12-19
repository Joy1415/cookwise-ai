"""
RAG系统主程序
"""

import os
import sys
import logging
from pathlib import Path

# 添加模块路径
sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv
from config import DEFAULT_CONFIG, RAGConfig
from rag_modules.query_trace import QueryTrace, RecipeSource
from rag_modules import (
    DataPreparationModule,
    IndexConstructionModule,
    RetrievalOptimizationModule,
    GenerationIntegrationModule
)

# 加载项目根目录下的环境变量
load_dotenv(Path(__file__).resolve().parent / ".env", override=True)
# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class RecipeRAGSystem:
    """食谱RAG系统主类"""

    def __init__(self, config: RAGConfig = None):
        """
        初始化RAG系统

        Args:
            config: RAG系统配置，默认使用DEFAULT_CONFIG
        """
        self.config = config or DEFAULT_CONFIG
        self.data_module = None
        self.index_module = None
        self.retrieval_module = None
        self.generation_module = None

        # 检查数据路径
        if not Path(self.config.data_path).exists():
            raise FileNotFoundError(f"数据路径不存在: {self.config.data_path}")

        # 检查API密钥
        if not os.getenv("DEEPSEEK_API_KEY"):
            raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")
    
    def initialize_system(self):
        """初始化所有模块"""
        print("🚀 正在初始化RAG系统...")

        # 1. 初始化数据准备模块
        print("初始化数据准备模块...")
        self.data_module = DataPreparationModule(self.config.data_path)

        # 2. 初始化索引构建模块
        print("初始化索引构建模块...")
        self.index_module = IndexConstructionModule(
            model_name=self.config.embedding_model,
            index_save_path=self.config.index_save_path
        )

        # 3. 初始化生成集成模块
        print("🤖 初始化生成集成模块...")
        self.generation_module = GenerationIntegrationModule(
            model_name=self.config.llm_model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        )

        print("✅ 系统初始化完成！")
    
    def build_knowledge_base(self):
        """构建知识库"""
        print("\n正在构建知识库...")

        # 1. 尝试加载已保存的索引
        vectorstore = self.index_module.load_index()

        if vectorstore is not None:
            print("✅ 成功加载已保存的向量索引！")
            # 仍需要加载文档和分块用于检索模块
            print("加载食谱文档...")
            self.data_module.load_documents()
            print("进行文本分块...")
            chunks = self.data_module.chunk_documents()
        else:
            print("未找到已保存的索引，开始构建新索引...")

            # 2. 加载文档
            print("加载食谱文档...")
            self.data_module.load_documents()

            # 3. 文本分块
            print("进行文本分块...")
            chunks = self.data_module.chunk_documents()

            # 4. 构建向量索引
            print("构建向量索引...")
            vectorstore = self.index_module.build_vector_index(chunks)

            # 5. 保存索引
            print("保存向量索引...")
            self.index_module.save_index()

        # 6. 初始化检索优化模块
        print("初始化检索优化...")
        self.retrieval_module = RetrievalOptimizationModule(vectorstore, chunks)

        # 7. 显示统计信息
        stats = self.data_module.get_statistics()
        print(f"\n📊 知识库统计:")
        print(f"   文档总数: {stats['total_documents']}")
        print(f"   文本块数: {stats['total_chunks']}")
        print(f"   菜品分类: {list(stats['categories'].keys())}")
        print(f"   难度分布: {stats['difficulties']}")

        print("✅ 知识库构建完成！")
    
    def ask_question(self, question: str, stream: bool = False):
        """
        回答用户问题

        Args:
            question: 用户问题
            stream: 是否使用流式输出

        Returns:
            生成的回答或生成器
        """
        answer, _ = self.ask_with_trace(question, stream)
        return answer

    def ask_with_trace(self, question: str, stream: bool = False):
        """返回 (回答或生成器, 本次检索记录)。流式耗时在消费完生成器后写入。"""
        if not all([self.retrieval_module, self.generation_module]):
            raise ValueError("请先构建知识库")

        trace = QueryTrace(question)
        generation = self.generation_module
        with trace.measure("查询分析"):
            intent = generation.analyze_query_intent(
                question, DataPreparationModule.get_supported_categories(),
                DataPreparationModule.get_supported_difficulties(),
            )
            trace.route = intent["route"]
            trace.corrected_query = intent["corrected_query"]
            trace.filters = self._extract_filters_from_query(trace.corrected_query)
            trace.filters.update(intent["filters"])

        trace.rewritten_query = trace.corrected_query
        if trace.route != "list":
            with trace.measure("查询重写"):
                trace.rewritten_query = generation.query_rewrite(trace.corrected_query)

        chunks = self.retrieval_module.search(
            trace.rewritten_query, trace.filters, self.config.top_k, trace,
        )
        if not chunks:
            trace.notice = "候选块均未通过筛选。" if trace.ranking else "两路检索均未召回文档。"
            return "抱歉，没有找到相关的食谱信息。请尝试其他菜品名称或关键词。", trace

        with trace.measure("食谱回溯"):
            parents = self.data_module.get_parent_documents(chunks)
            if not parents:
                trace.notice = "已命中子块，但找不到对应的原文。请检查索引与知识库是否一致。"
                return "暂时无法读取匹配的食谱原文。", trace
            docs = parents
            if trace.route != "list":
                docs = [doc for doc, _ in generation.context_entries(parents)]
                if len(docs) < len(parents):
                    trace.notice = f"受上下文长度限制，{len(parents) - len(docs)} 篇食谱未送入模型。"
                if not docs:
                    return "匹配的食谱过长，无法放入当前上下文。", trace
            trace.sources = [self._source(doc, chunks) for doc in docs]

        if trace.route == "list":
            with trace.measure("整理推荐"):
                return generation.generate_list_answer(question, docs), trace

        if stream:
            generate = (generation.generate_step_by_step_answer_stream if trace.route == "detail"
                        else generation.generate_basic_answer_stream)

            def timed_stream():
                with trace.measure("流式回答"):
                    yield from generate(question, docs)

            return timed_stream(), trace

        generate = (generation.generate_step_by_step_answer if trace.route == "detail"
                    else generation.generate_basic_answer)
        with trace.measure("生成回答"):
            return generate(question, docs), trace

    def _source(self, doc, chunks) -> RecipeSource:
        """保存知识库相对路径与命中片段，不把本机绝对路径写到网页。"""
        meta = doc.metadata
        path = Path(meta.get("source", ""))
        try:
            relative = path.resolve().relative_to(Path(self.config.data_path).resolve()).as_posix()
        except ValueError:
            relative = path.name
        excerpts = [
            chunk.page_content.strip()[:240] for chunk in chunks
            if chunk.metadata.get("parent_id") == meta["parent_id"]
        ]
        return RecipeSource(meta.get("dish_name", "未知菜品"), relative,
                            meta.get("category", "未知"), meta.get("difficulty", "未知"), excerpts)
    
    def _extract_filters_from_query(self, query: str) -> dict:
        """
        从用户问题中提取元数据过滤条件
        """
        filters = {}
        # 分类关键词
        category_keywords = DataPreparationModule.get_supported_categories()
        for cat in category_keywords:
            if cat in query:
                filters['category'] = cat
                break

        # 难度关键词
        difficulty_keywords = DataPreparationModule.get_supported_difficulties()
        for diff in sorted(difficulty_keywords, key=len, reverse=True):
            if diff in query:
                filters['difficulty'] = diff
                break

        return filters
    
    def run_interactive(self):
        """运行交互式问答"""
        print("=" * 60)
        print("🍽️  尝尝咸淡RAG系统 - 交互式问答  🍽️")
        print("=" * 60)
        print("💡 解决您的选择困难症，告别'今天吃什么'的世纪难题！")
        
        # 初始化系统
        self.initialize_system()
        
        # 构建知识库
        self.build_knowledge_base()
        
        print("\n交互式问答 (输入'退出'结束):")
        
        while True:
            try:
                user_input = input("\n您的问题: ").strip()
                if user_input.lower() in ['退出', 'quit', 'exit', '']:
                    break
                
                # 询问是否使用流式输出
                stream_choice = input("是否使用流式输出? (y/n, 默认y): ").strip().lower()
                use_stream = stream_choice != 'n'

                print("\n回答:")
                if use_stream:
                    # 流式输出
                    for chunk in self.ask_question(user_input, stream=True):
                        print(chunk, end="", flush=True)
                    print("\n")
                else:
                    # 普通输出
                    answer = self.ask_question(user_input, stream=False)
                    print(f"{answer}\n")
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"处理问题时出错: {e}")
        
        print("\n感谢使用尝尝咸淡RAG系统！")


def main():
    """主函数"""
    try:
        # 创建RAG系统
        rag_system = RecipeRAGSystem()
        
        # 运行交互式问答
        rag_system.run_interactive()
        
    except Exception as e:
        logger.error(f"系统运行出错: {e}")
        print(f"系统错误: {e}")

if __name__ == "__main__":
    main()
