"""
检索优化模块
"""

import logging
from typing import List, Dict, Any

import jieba
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from .query_trace import QueryTrace, RankedChunk

logger = logging.getLogger(__name__)

class RetrievalOptimizationModule:
    """检索优化模块 - 负责混合检索和过滤"""
    
    def __init__(self, vectorstore: FAISS, chunks: List[Document]):
        """
        初始化检索优化模块
        
        Args:
            vectorstore: FAISS向量存储
            chunks: 文档块列表
        """
        self.vectorstore = vectorstore
        self.chunks = chunks
        self.setup_retrievers()

    def setup_retrievers(self):
        """设置向量检索器和BM25检索器"""
        logger.info("正在设置检索器...")

        # 向量检索器
        self.vector_retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

        # BM25检索器（用jieba对中文分词，默认的空格分词对中文无效）
        self.bm25_retriever = BM25Retriever.from_documents(
            self.chunks,
            k=5,
            preprocess_func=jieba.lcut
        )

        logger.info("检索器设置完成")
    
    def hybrid_search(self, query: str, top_k: int = 3) -> List[Document]:
        """
        混合检索 - 结合向量检索和BM25检索，使用RRF重排

        Args:
            query: 查询文本
            top_k: 返回结果数量

        Returns:
            检索到的文档列表
        """
        return self.search(query, {}, top_k, QueryTrace(query))
    
    def metadata_filtered_search(self, query: str, filters: Dict[str, Any], top_k: int = 5) -> List[Document]:
        """
        带元数据过滤的检索
        
        Args:
            query: 查询文本
            filters: 元数据过滤条件
            top_k: 返回结果数量
            
        Returns:
            过滤后的文档列表
        """
        return self.search(query, filters, top_k, QueryTrace(query))

    def search(self, query: str, filters: Dict[str, Any], top_k: int,
               trace: QueryTrace) -> List[Document]:
        """一次召回同时获得结果和解释，避免为展示排名重复检索。"""
        with trace.measure("向量召回"):
            vector_docs = self.vector_retriever.invoke(query)
        with trace.measure("BM25 召回"):
            bm25_docs = self.bm25_retriever.invoke(query)
        with trace.measure("RRF 融合"):
            ranked = self._rrf_rerank(vector_docs, bm25_docs)

        selected = []
        with trace.measure("筛选"):
            limit = top_k * 3 if filters else top_k
            for rank, doc in enumerate(ranked, 1):
                meta = doc.metadata
                if rank > limit:
                    outcome = "超出候选范围" if filters else "未进 Top-K"
                elif any(key not in meta or meta[key] not in (v if isinstance(v, list) else [v])
                         for key, v in filters.items()):
                    outcome = "条件不符"
                elif len(selected) >= top_k:
                    outcome = "未进 Top-K"
                else:
                    outcome = "入选"
                    selected.append(doc)

                section = meta.get("三级标题") or meta.get("二级标题") or "概述"
                trace.ranking.append(RankedChunk(
                    dish=meta.get("dish_name", "未知菜品"), section=section,
                    vector_rank=meta.get("vector_rank"), bm25_rank=meta.get("bm25_rank"),
                    score=meta["rrf_score"], outcome=outcome,
                ))
        return selected

    def _rrf_rerank(self, vector_docs: List[Document], bm25_docs: List[Document], k: int = 60) -> List[Document]:
        """
        使用RRF (Reciprocal Rank Fusion) 算法重排文档

        Args:
            vector_docs: 向量检索结果
            bm25_docs: BM25检索结果
            k: RRF参数，用于平滑排名

        Returns:
            重排后的文档列表
        """
        merged = {}
        for channel, docs in (("vector_rank", vector_docs), ("bm25_rank", bm25_docs)):
            for rank, doc in enumerate(docs, 1):
                # 重新分块会生成新的 chunk_id。用父文档和块位置区分同文不同源。
                meta = doc.metadata
                key = (meta.get("parent_id", meta.get("source")), meta.get("chunk_index"), doc.page_content)
                if key not in merged:
                    # 检索器由多个会话共享，不能把本轮的分数写回原始 Document。
                    merged[key] = doc.model_copy(update={"metadata": {
                        **meta, "rrf_score": 0.0, "vector_rank": None, "bm25_rank": None,
                    }})
                result = merged[key].metadata
                if result[channel] is None:
                    result[channel] = rank
                    result["rrf_score"] += 1 / (k + rank)

        return sorted(merged.values(), key=lambda doc: doc.metadata["rrf_score"], reverse=True)
