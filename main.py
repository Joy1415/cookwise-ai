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

        # 1. 加载文档并分块（很快；BM25 和父文档回溯本来就需要它们）
        print("加载食谱文档...")
        self.data_module.load_documents()
        print("进行文本分块...")
        chunks = self.data_module.chunk_documents()

        # 2. 只有指纹一致时才复用缓存的向量索引（向量化是最慢的一步）
        fingerprint = self.index_module.compute_fingerprint(chunks)
        vectorstore = self.index_module.load_index(fingerprint)

        if vectorstore is not None:
            print("✅ 成功加载已保存的向量索引！")
        else:
            print("未找到可用的索引缓存，开始构建新索引...")
            vectorstore = self.index_module.build_vector_index(chunks)
            print("保存向量索引...")
            self.index_module.save_index(fingerprint)

        # 3. 初始化检索优化模块
        print("初始化检索优化...")
        self.retrieval_module = RetrievalOptimizationModule(
            vectorstore,
            chunks,
            candidate_k=self.config.candidate_k,
        )

        # 4. 显示统计信息
        stats = self.data_module.get_statistics()
        print(f"\n📊 知识库统计:")
        print(f"   文档总数: {stats['total_documents']}")
        print(f"   文本块数: {stats['total_chunks']}")
        print(f"   菜品分类: {list(stats['categories'].keys())}")
        print(f"   难度分布: {stats['difficulties']}")

        print("✅ 知识库构建完成！")
    
    def ask_question(self, question: str, stream: bool = False, return_sources: bool = False):
        """
        回答用户问题

        Args:
            question: 用户问题
            stream: 是否使用流式输出
            return_sources: 是否返回源文档

        Returns:
            生成的回答或生成器
        """
        if not all([self.retrieval_module, self.generation_module]):
            raise ValueError("请先构建知识库")
        
        print(f"\n❓ 用户问题: {question}")

        # 1. 查询路由 + 错别字纠错 + 元数据过滤提取（单次 LLM 调用）
        categories = DataPreparationModule.get_supported_categories()
        difficulties = DataPreparationModule.get_supported_difficulties()
        intent = self.generation_module.analyze_query_intent(question, categories, difficulties)
        route_type = intent["route"]
        effective_query = intent["corrected_query"]
        print(f"🎯 查询类型: {route_type}")
        if effective_query != question:
            print(f"✏️ 错别字纠错: '{question}' → '{effective_query}'")

        # 2. 智能查询重写（根据路由类型）
        if route_type == 'list':
            # 列表查询保持纠错后的原查询
            rewritten_query = effective_query
            print(f"📝 列表查询保持原样: {effective_query}")
        else:
            # 详细查询和一般查询使用智能重写
            print("🤖 智能分析查询...")
            rewritten_query = self.generation_module.query_rewrite(effective_query)

        # 3. 检索相关子块（规则提取与 LLM 结构化提取合并，LLM 优先）
        print("🔍 检索相关文档...")
        filters = self._extract_filters_from_query(effective_query)
        filters.update(intent["filters"])

        # 查询分析快照：后面给网页「检索详情」用，先只放分析阶段信息
        analysis = {
            "question": question,
            "corrected_query": effective_query,
            "rewritten_query": rewritten_query,
            "route": route_type,
            "filters": filters,
        }

        if filters:
            print(f"应用过滤条件: {filters}")

        # 统一走带排名的检索，便于网页展示向量/BM25/RRF 过程
        # 列表查询要的是“多道不同的菜”，所以放宽数量并按食谱去重
        is_list = route_type == 'list'
        relevant_chunks, ranking = self.retrieval_module.search_with_ranking(
            rewritten_query,
            filters,
            self.config.list_top_k if is_list else self.config.top_k,
            diverse=is_list,
        )
        analysis["ranking"] = ranking

        # 显示检索到的子块信息
        if relevant_chunks:
            chunk_info = []
            for chunk in relevant_chunks:
                dish_name = chunk.metadata.get('dish_name', '未知菜品')
                # 尝试从内容中提取章节标题
                content_preview = chunk.page_content[:100].strip()
                if content_preview.startswith('#'):
                    # 如果是标题开头，提取标题（仅取第一行）
                    title_end = content_preview.find('\n') if '\n' in content_preview else len(content_preview)
                    section_title = content_preview[:title_end].replace('#', '').strip()
                    chunk_info.append(f"{dish_name}({section_title})")
                else:
                    chunk_info.append(f"{dish_name}(内容片段)")

            print(f"找到 {len(relevant_chunks)} 个相关文档块: {', '.join(chunk_info)}")
        else:
            print(f"找到 {len(relevant_chunks)} 个相关文档块")

        # 4. 检查是否找到相关内容
        if not relevant_chunks:
            answer = "抱歉，没有找到相关的食谱信息。请尝试其他菜品名称或关键词。"
            if return_sources:
                return answer, [], analysis
            return answer

        # 5. 根据路由类型选择回答方式
        if route_type == 'list':
            # 列表查询：直接返回菜品名称列表
            print("📋 生成菜品列表...")
            relevant_docs = self.data_module.get_parent_documents(relevant_chunks)

            # 显示找到的文档名称
            doc_names = []
            for doc in relevant_docs:
                dish_name = doc.metadata.get('dish_name', '未知菜品')
                doc_names.append(dish_name)

            if doc_names:
                print(f"找到文档: {', '.join(doc_names)}")

            answer = self.generation_module.generate_list_answer(question, relevant_docs)
        else:
            # 详细查询：获取完整文档并生成详细回答
            print("获取完整文档...")
            relevant_docs = self.data_module.get_parent_documents(relevant_chunks)

            # 显示找到的文档名称
            doc_names = []
            for doc in relevant_docs:
                dish_name = doc.metadata.get('dish_name', '未知菜品')
                doc_names.append(dish_name)

            if doc_names:
                print(f"找到文档: {', '.join(doc_names)}")
            else:
                print(f"对应 {len(relevant_docs)} 个完整文档")

            print("✍️ 生成详细回答...")

            # 根据路由类型自动选择回答模式
            if route_type == "detail":
                # 详细查询使用分步指导模式
                if stream:
                    answer = self.generation_module.generate_step_by_step_answer_stream(question, relevant_docs)
                else:
                    answer = self.generation_module.generate_step_by_step_answer(question, relevant_docs)
            else:
                # 一般查询使用基础回答模式
                if stream:
                    answer = self.generation_module.generate_basic_answer_stream(question, relevant_docs)
                else:
                    answer = self.generation_module.generate_basic_answer(question, relevant_docs)

        # return_sources=True 时返回三样东西：回答、参考食谱、查询分析
        if return_sources:
            sources = []
            for doc in relevant_docs:
                sources.append({
                    "dish_name": doc.metadata.get("dish_name", "未知菜品"),
                    "category": doc.metadata.get("category", "未知"),
                    "difficulty": doc.metadata.get("difficulty", "未知"),
                    "preview": doc.page_content[:150].strip(),
                })
            return answer, sources, analysis

        return answer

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
