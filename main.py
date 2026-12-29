"""
RAG系统主程序
"""

import logging
import sys
from collections.abc import Iterator
from pathlib import Path

from langchain_core.documents import Document

# 添加模块路径
sys.path.append(str(Path(__file__).parent))

from config import DEFAULT_CONFIG, RAGConfig, resolve_model
from rag_modules import (
    DataPreparationModule,
    GenerationIntegrationModule,
    IndexConstructionModule,
    RequestStats,
    RetrievalOptimizationModule,
)
from rag_modules.cache import Answer, CacheRequest, Intent, Retrieval, SharedCache
from rag_modules.citations import validate_answer
from rag_modules.generation_integration import prepare_context
from rag_modules.observability import setup_logging

logger = logging.getLogger(__name__)

NO_RESULT_ANSWER = "抱歉，没有找到相关的食谱信息。请尝试其他菜品名称或关键词。"
REFUSE_ANSWER = "知识库里没有找到和这个问题足够相关的食谱，暂时无法回答。可以换个菜名试试。"


class RecipeRAGSystem:
    """食谱RAG系统主类"""

    cache: SharedCache | None = None

    def __init__(self, config: RAGConfig | None = None):
        """
        初始化RAG系统

        Args:
            config: RAG系统配置，默认使用DEFAULT_CONFIG
        """
        self.config = config or DEFAULT_CONFIG
        self.data_module: DataPreparationModule | None = None
        self.index_module: IndexConstructionModule | None = None
        self.retrieval_module: RetrievalOptimizationModule | None = None
        self.generation_module: GenerationIntegrationModule | None = None

        # 检查数据路径
        if not Path(self.config.data_path).is_dir():
            raise FileNotFoundError(f"数据路径不存在: {self.config.data_path}")

    def initialize_system(self, *, retrieval_only: bool = False):
        """仅检索评测不需要密钥，也不创建生成客户端。"""
        key = self.config.deepseek_api_key
        if not retrieval_only and (key is None or not key.get_secret_value().strip()):
            raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")
        logger.info("正在初始化 RAG 系统")

        # 1. 初始化数据准备模块
        logger.info("初始化数据准备模块")
        self.data_module = DataPreparationModule(self.config.data_path)

        # 2. 初始化索引构建模块
        logger.info("初始化索引构建模块")
        self.index_module = IndexConstructionModule(
            model_name=self.config.embedding_model, index_save_path=self.config.index_save_path
        )
        if retrieval_only:
            self.generation_module = None
            return

        # 3. 初始化生成集成模块
        logger.info("初始化生成集成模块")
        self.generation_module = GenerationIntegrationModule(
            model_name=self.config.llm_model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            max_context_length=self.config.max_context_length,
            api_key=self.config.deepseek_api_key,
            base_url=self.config.llm_base_url,
            timeout=self.config.llm_timeout,
            max_retries=self.config.llm_max_retries,
        )

        logger.info("系统初始化完成")

    def _load_reranker(self):
        """加载重排模型；失败时（如无法下载模型）降级为不重排，不影响主流程"""
        if not self.config.use_rerank:
            return None
        try:
            from rag_modules.reranker import CrossEncoderReranker

            return CrossEncoderReranker(
                resolve_model(self.config.rerank_model),
                max_length=self.config.rerank_max_length,
            )
        except Exception as exc:
            logger.warning(f"重排模型加载失败，将跳过重排: {exc}", exc_info=True)
            return None

    def build_knowledge_base(self):
        """构建知识库"""
        if self.data_module is None or self.index_module is None:
            raise RuntimeError("请先调用 initialize_system()")
        logger.info("正在构建知识库")

        # 1. 加载文档并分块（很快；BM25 和父文档回溯本来就需要它们）
        logger.info("加载食谱文档")
        if not self.data_module.load_documents():
            raise ValueError(f"未找到可用的 Markdown 食谱，请检查数据目录: {self.config.data_path}")
        logger.info("进行文本分块")
        chunks = self.data_module.chunk_documents()

        # 2. 只有指纹一致时才复用缓存的向量索引（向量化是最慢的一步）
        fingerprint = self.index_module.compute_fingerprint(chunks)
        vectorstore = self.index_module.load_index(fingerprint)

        if vectorstore is not None:
            logger.info("成功加载已保存的向量索引")
        else:
            logger.info("未找到可用的索引缓存，开始构建新索引")
            vectorstore = self.index_module.build_vector_index(chunks)
            logger.info("保存向量索引")
            self.index_module.save_index(fingerprint)

        # 3. 初始化检索优化模块
        logger.info("初始化检索优化")
        self.retrieval_module = RetrievalOptimizationModule(
            vectorstore,
            chunks,
            candidate_k=self.config.candidate_k,
            reranker=self._load_reranker(),
            rerank_candidates=self.config.rerank_candidates,
        )

        self.cache = None
        if self.config.redis_url and self.generation_module is not None:
            self.cache = SharedCache(self.config, fingerprint, self.retrieval_module.reranker is not None)

        # 4. 显示统计信息
        stats = self.data_module.get_statistics()
        logger.info(
            "知识库统计: 文档 %d 个, 文本块 %d 个, 分类 %s, 难度分布 %s, 重排模型 %s",
            stats["total_documents"],
            stats["total_chunks"],
            list(stats["categories"].keys()),
            stats["difficulties"],
            self.config.rerank_model if self.retrieval_module.reranker else "未启用",
        )
        logger.info("知识库构建完成")

    def ask_question(
        self,
        question: str,
        stream: bool = False,
        return_sources: bool = False,
        history: list[dict[str, str]] | None = None,
    ):
        """
        回答用户问题

        Args:
            question: 用户问题
            stream: 是否使用流式输出
            return_sources: 是否同时返回参考食谱和查询分析
            history: 之前的对话 [{"role": "user"|"assistant", "content": "..."}]，用于补全追问

        Returns:
            stream=False 时为回答字符串，stream=True 时为文本生成器（无结果时仍是字符串）；
            return_sources=True 时返回 (回答, 参考食谱, 查询分析)。
            查询分析里的 stats 是 RequestStats 对象，流式输出消费完后才包含生成阶段的数据。
        """
        question = question.strip()
        if not question:
            raise ValueError("问题不能为空")
        logger.info("收到问题，长度 %d 字", len(question))
        stats = RequestStats()
        cache = CacheRequest(self.cache, stats)
        streaming = False
        try:
            # 有历史时不共享分析和完整回答，避免同一句追问串到别的对话。
            saved = None if history else cache.read("answer", question, Answer)
            if saved:
                answer, sources = saved["text"], saved["sources"]
                analysis = {**saved["analysis"], "stats": stats}
                if stream:
                    answer = iter([answer])
                else:
                    analysis["context"] = saved["context"]
            else:
                answer, sources, analysis = self._compute(question, stream, history, cache)
                streaming = not isinstance(answer, str)
            if self.cache:
                logger.info("缓存状态 %s", stats.cache)
            return (answer, sources, analysis) if return_sources else answer
        finally:
            # 流式生成器消费完毕后自行释放，不能在返回迭代器时提前释放。
            if not streaming:
                cache.release()

    def _compute(self, question: str, stream: bool, history: list[dict[str, str]] | None, cache: CacheRequest):
        if self.data_module is None or self.retrieval_module is None or self.generation_module is None:
            raise ValueError("请先构建知识库")
        stats = cache.stats

        # 1. 联合查询分析：追问补全 + 错别字纠错 + 路由 + 检索查询改写 + 过滤条件（单次 LLM 调用）
        intent = None if history else cache.read("analysis", question, Intent)
        if intent is None:
            intent = self.generation_module.analyze_query(
                question,
                DataPreparationModule.get_supported_categories(),
                DataPreparationModule.get_supported_difficulties(),
                history=history,
                stats=stats,
            )
            if not intent["degraded"]:
                cache.write("analysis", intent)
        route_type = intent["route"]
        effective_query = intent["standalone_query"]
        search_query = intent["search_query"]
        logger.info("查询类型: %s", route_type)
        if effective_query != question:
            logger.debug("问题补全/纠错: %r -> %r", question, effective_query)
        if search_query != effective_query:
            logger.debug("检索查询改写: %r", search_query)

        # 2. 过滤条件：规则提取与 LLM 结构化提取合并，LLM 优先
        filters = self._extract_filters_from_query(effective_query)
        filters.update(intent["filters"])
        if filters:
            logger.debug("应用过滤条件: %s", filters)

        # 3. 检索。列表查询要的是“多道不同的菜”，所以放宽数量并按食谱去重
        logger.info("检索相关文档")
        is_list = route_type == "list"
        top_k = self.config.list_top_k if is_list else self.config.top_k
        cached = cache.read("retrieval", [search_query, filters, top_k, is_list], Retrieval)
        if cached:
            relevant_chunks = [Document(page_content="", metadata=meta) for meta in cached["chunks"]]
            ranking = cached["ranking"]
        else:
            with stats.track("检索"):
                relevant_chunks, ranking = self.retrieval_module.search_with_ranking(
                    search_query, filters, top_k, diverse=is_list
                )
            chunks = [{k: doc.metadata.get(k) for k in ("parent_id", "rerank_score")} for doc in relevant_chunks]
            cache.write("retrieval", {"chunks": chunks, "ranking": ranking})

        top_score = self._top_rerank_score(relevant_chunks)
        analysis = {
            "question": question,
            "corrected_query": effective_query,
            "rewritten_query": search_query,
            "route": route_type,
            "filters": filters,
            "degraded": intent["degraded"],
            "reranked": self.retrieval_module.reranker is not None,
            "ranking": ranking,
            "top_score": top_score,
            "refused": False,
            "citations": None,
            "stats": stats,
        }

        if not relevant_chunks:
            logger.info("未找到相关文档块")
            analysis["refused"] = True
            return NO_RESULT_ANSWER, [], analysis

        # 推荐类问题比较宽泛，最高分天然偏低。重排模型不可用时没有分数，也不能按阈值拒答。
        if self._should_refuse(route_type, top_score):
            logger.info("最高重排分数 %.6f 低于阈值 %.6f，拒答", top_score, self.config.refuse_threshold)
            analysis["refused"] = True
            return REFUSE_ANSWER, [], analysis

        # 4. 子块回溯父文档（完整食谱）
        relevant_docs = self.data_module.get_parent_documents(relevant_chunks)
        mode = {"list": "recommend", "detail": "step_by_step"}.get(route_type, "basic")
        context, used_docs = prepare_context(relevant_docs, mode, self.config.max_context_length)
        if not used_docs:
            logger.warning("未找到可放入上下文的父文档")
            analysis["refused"] = True
            return NO_RESULT_ANSWER, [], analysis

        sources = [
            {
                "dish_name": doc.metadata.get("dish_name", "未知菜品"),
                "category": doc.metadata.get("category", "未知"),
                "difficulty": doc.metadata.get("difficulty", "未知"),
                "preview": doc.page_content[:150].strip(),
            }
            for doc in used_docs
        ]
        # 5. 评测裁判使用生成时的原始上下文，避免按菜名反查时混淆同名食谱。
        if not stream:
            analysis["context"] = context
        logger.info("生成回答（%s）", mode)

        def finish(text: str):
            citations = validate_answer(text, sources, refused=False)
            analysis["citations"] = citations
            if citations and citations["has_citation"] and not citations["invalid"] and not intent["degraded"]:
                public = {k: v for k, v in analysis.items() if k not in {"stats", "context"}}
                cache.write("answer", {"text": text, "sources": sources, "analysis": public, "context": context})

        def complete_stream(tokens: Iterator[str]) -> Iterator[str]:
            parts = []
            try:
                for token in tokens:
                    parts.append(token)
                    yield token
                finish("".join(parts))
            finally:
                cache.release()

        answer: str | Iterator[str]
        if stream:
            answer = complete_stream(self.generation_module.stream_answer(effective_query, context, mode, stats))
        else:
            answer = self.generation_module.generate_answer(effective_query, context, mode, stats)
            finish(answer)
        return answer, sources, analysis

    @staticmethod
    def _top_rerank_score(chunks: list) -> float | None:
        scores = [chunk.metadata.get("rerank_score") for chunk in chunks]
        present = [float(score) for score in scores if score is not None]
        return max(present) if present else None

    def _should_refuse(self, route_type: str, top_score: float | None) -> bool:
        threshold = self.config.refuse_threshold
        if self.retrieval_module is None or self.retrieval_module.reranker is None:
            return False
        if threshold is None or route_type == "list" or top_score is None:
            return False
        return top_score < threshold

    def _extract_filters_from_query(self, query: str) -> dict:
        """
        从用户问题中提取元数据过滤条件（规则兜底，LLM 结构化提取失败时仍能过滤）
        """
        filters = {}
        # 分类关键词
        for cat in DataPreparationModule.get_supported_categories():
            if cat in query:
                filters["category"] = cat
                break

        # 难度关键词：先匹配长的，避免“非常简单”被识别成“简单”
        difficulty_keywords = DataPreparationModule.get_supported_difficulties()
        for diff in sorted(difficulty_keywords, key=len, reverse=True):
            if diff in query:
                filters["difficulty"] = diff
                break

        return filters

    def run_interactive(self):
        """运行交互式问答（支持多轮追问）"""
        print("=" * 60)
        print("🍽️  尝尝咸淡RAG系统 - 交互式问答  🍽️")
        print("=" * 60)
        print("💡 解决您的选择困难症，告别'今天吃什么'的世纪难题！")

        self.initialize_system()
        self.build_knowledge_base()

        print("\n交互式问答 (输入'退出'结束，输入'清空'开始新对话):")
        history: list[dict[str, str]] = []

        while True:
            try:
                user_input = input("\n您的问题: ").strip()
                if user_input.lower() in ["退出", "quit", "exit", ""]:
                    break
                if user_input == "清空":
                    history = []
                    print("已开始新对话")
                    continue

                print("\n回答:")
                result, sources, analysis = self.ask_question(
                    user_input, stream=True, return_sources=True, history=history
                )
                if isinstance(result, str):
                    answer = result
                    print(answer)
                else:
                    parts = []
                    for chunk in result:
                        print(chunk, end="", flush=True)
                        parts.append(chunk)
                    answer = "".join(parts)
                    print()

                validate_answer(answer, sources, refused=analysis["refused"])
                history += [
                    {"role": "user", "content": user_input},
                    {"role": "assistant", "content": answer},
                ]

            except (KeyboardInterrupt, EOFError):
                break
            except Exception:
                logger.exception("处理问题时出错")

        print("\n感谢使用尝尝咸淡RAG系统！")


def main():
    """主函数"""
    setup_logging(DEFAULT_CONFIG.log_level)
    try:
        rag_system = RecipeRAGSystem()
        rag_system.run_interactive()
    except Exception:
        logger.exception("系统运行出错")


if __name__ == "__main__":
    main()
