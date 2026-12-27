"""
检索优化模块
"""

import logging
import re
from typing import Any

import jieba
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

# 问句里的高频虚词。不去掉的话，正文里恰好多次出现“怎么”“做”的食谱会靠这些词拿高分
STOPWORDS = {
    "的",
    "了",
    "吗",
    "呢",
    "吧",
    "啊",
    "和",
    "与",
    "或",
    "是",
    "在",
    "有",
    "我",
    "你",
    "要",
    "想",
    "怎么",
    "怎样",
    "如何",
    "什么",
    "哪些",
    "哪个",
    "可以",
    "能",
    "一下",
    "一些",
    "一个",
    "几个",
    "做",
    "做法",
    "好吃",
    "需要",
    "步骤",
    "方法",
    "多久",
    "点",
    "用",
    "来",
    "吃",
}


def tokenize(text: str) -> list[str]:
    """jieba 分词 + 去停用词 + 去标点空白"""
    return [
        token
        for token in jieba.lcut(text)
        if token.strip() and token not in STOPWORDS and not re.fullmatch(r"[\W_]+", token)
    ]


def matches_filters(metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
    """元数据是否满足全部过滤条件；条件值可以是单个值或候选值列表。"""
    for key, value in filters.items():
        allowed = value if isinstance(value, (list, tuple, set)) else [value]
        if metadata.get(key) not in allowed:
            return False
    return True


class RetrievalOptimizationModule:
    """检索优化模块 - 负责混合检索、元数据前过滤、RRF 融合与可选重排"""

    def __init__(
        self,
        vectorstore: FAISS,
        chunks: list[Document],
        candidate_k: int = 20,
        reranker=None,
        rerank_candidates: int = 30,
    ):
        """
        初始化检索优化模块

        Args:
            vectorstore: FAISS向量存储
            chunks: 文档块列表（必须与向量索引中的块一致）
            candidate_k: 每一路召回的候选数量
            reranker: 可选的重排器，需提供 rerank(query, docs) -> List[float]
            rerank_candidates: 只对 RRF 排名前 N 的块做重排（重排耗时与候选数成正比）
        """
        self.vectorstore = vectorstore
        self.chunks = chunks
        self.candidate_k = candidate_k
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates
        self.setup_retrievers()

    def setup_retrievers(self):
        """预先分词并构建 BM25 统计量"""
        logger.info("正在设置检索器...")

        # 用 jieba 对中文分词，默认的空格分词对中文无效
        tokenized_corpus = [tokenize(chunk.page_content) for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        logger.info("检索器设置完成")

    def vector_search(self, query: str, filters: dict[str, Any] | None = None, k: int | None = None) -> list[Document]:
        """
        向量检索（带元数据前过滤）。

        LangChain 的 FAISS 过滤实现是：先取 fetch_k 个最近邻，再按条件筛。
        fetch_k 太小时，符合条件的文档可能根本进不了候选。这里语料只有几千块，
        直接把 fetch_k 设为全量，等价于“先过滤、再排序”。
        语料很大时应换成原生支持过滤检索的向量库（Milvus、Qdrant 等）。
        """
        k = k or self.candidate_k
        if not filters:
            return self.vectorstore.similarity_search(query, k=k)
        return self.vectorstore.similarity_search(
            query,
            k=k,
            filter=lambda meta: matches_filters(meta, filters),
            fetch_k=self.vectorstore.index.ntotal,
        )

    def bm25_search(self, query: str, filters: dict[str, Any] | None = None, k: int | None = None) -> list[Document]:
        """
        BM25 检索（带元数据前过滤）。

        IDF 等统计量仍基于全量语料计算，只是把不满足条件的块排除在排序之外。
        """
        k = k or self.candidate_k
        scores = self.bm25.get_scores(tokenize(query))
        candidates = [
            i
            for i, chunk in enumerate(self.chunks)
            if scores[i] > 0 and (not filters or matches_filters(chunk.metadata, filters))
        ]
        candidates.sort(key=lambda i: scores[i], reverse=True)
        return [self.chunks[i] for i in candidates[:k]]

    def hybrid_search(self, query: str, top_k: int = 3) -> list[Document]:
        """混合检索：兼容旧接口，内部走带排名的统一检索。"""
        docs, _ = self.search_with_ranking(query, {}, top_k)
        return docs

    def metadata_filtered_search(self, query: str, filters: dict[str, Any], top_k: int = 5) -> list[Document]:
        """带元数据过滤的检索：兼容旧接口。"""
        docs, _ = self.search_with_ranking(query, filters, top_k)
        return docs

    def search_with_ranking(
        self,
        query: str,
        filters: dict[str, Any] | None,
        top_k: int,
        diverse: bool = False,
        use_rerank: bool = True,
    ) -> tuple[list[Document], list[dict[str, Any]]]:
        """
        一次检索同时返回：
        1. 最终入选的文档块
        2. 完整排名表（给网页「召回与排名」展示）

        Args:
            query: 检索查询
            filters: 元数据过滤条件（在召回阶段生效）
            top_k: 最终入选块数
            diverse: 为 True 时每篇食谱最多入选一个块，适合“推荐几道菜”这类列表查询
            use_rerank: 配置了重排器时是否启用
        """
        filters = filters or {}
        vector_docs = self.vector_search(query, filters)
        bm25_docs = self.bm25_search(query, filters)
        ranked = self._rrf_rerank(vector_docs, bm25_docs)

        if use_rerank and self.reranker is not None and ranked:
            ranked = self._apply_rerank(query, ranked)

        selected: list[Document] = []
        selected_parents = set()
        ranking: list[dict[str, Any]] = []

        for doc in ranked:
            meta = doc.metadata
            parent_id = meta.get("parent_id")

            if diverse and parent_id in selected_parents:
                outcome = "同一食谱已入选"
            elif len(selected) >= top_k:
                outcome = "未进 Top-K"
            else:
                outcome = "入选"
                selected.append(doc)
                selected_parents.add(parent_id)

            section = meta.get("三级标题") or meta.get("二级标题") or "概述"
            ranking.append(
                {
                    "dish": meta.get("dish_name", "未知菜品"),
                    "section": section,
                    "vector_rank": meta.get("vector_rank"),
                    "bm25_rank": meta.get("bm25_rank"),
                    "score": meta.get("rrf_score", 0.0),
                    "rerank_score": meta.get("rerank_score"),
                    "outcome": outcome,
                }
            )

        return selected, ranking

    def _apply_rerank(self, query: str, docs: list[Document]) -> list[Document]:
        """用 Cross-Encoder 对 RRF 前 N 个候选精排，其余保持 RRF 顺序排在后面。"""
        head, tail = docs[: self.rerank_candidates], docs[self.rerank_candidates :]
        scores = self.reranker.rerank(query, head)
        rescored = [
            doc.model_copy(update={"metadata": {**doc.metadata, "rerank_score": float(score)}})
            for doc, score in zip(head, scores, strict=True)
        ]
        rescored.sort(key=lambda d: d.metadata["rerank_score"], reverse=True)
        return rescored + tail

    def _rrf_rerank(self, vector_docs: list[Document], bm25_docs: list[Document], k: int = 60) -> list[Document]:
        """
        使用 RRF 融合两路召回结果：score = Σ 1 / (k + 名次)。

        注意：不把分数写回原始 Document，避免污染被多个请求共享的检索结果。
        """
        merged: dict[str, Document] = {}

        for channel, docs in (("vector_rank", vector_docs), ("bm25_rank", bm25_docs)):
            for rank, doc in enumerate(docs, 1):
                meta = doc.metadata
                key = meta.get("chunk_id") or doc.page_content
                if key not in merged:
                    merged[key] = doc.model_copy(
                        update={
                            "metadata": {
                                **meta,
                                "rrf_score": 0.0,
                                "vector_rank": None,
                                "bm25_rank": None,
                            }
                        }
                    )
                result = merged[key].metadata
                if result[channel] is None:
                    result[channel] = rank
                    result["rrf_score"] += 1.0 / (k + rank)

        reranked_docs = sorted(
            merged.values(),
            key=lambda item: item.metadata["rrf_score"],
            reverse=True,
        )
        logger.info(
            "RRF重排完成: 向量检索%s个文档, BM25检索%s个文档, 合并后%s个文档",
            len(vector_docs),
            len(bm25_docs),
            len(reranked_docs),
        )
        return reranked_docs
