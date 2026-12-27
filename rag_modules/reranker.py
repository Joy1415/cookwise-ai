"""
重排模块：用 Cross-Encoder 对候选块精排

Bi-Encoder（向量检索用的 embedding 模型）把问题和文档分别编码成向量再比较，
文档向量可以提前算好，所以快，适合从全库里粗召回；但问题和文档之间没有交互，精度有限。
Cross-Encoder 把“问题 + 文档”拼成一条输入一起编码，模型能逐词对照两者，精度高，
但每个候选都要跑一次模型，只能用于少量候选的精排。
所以典型做法是两阶段：向量/BM25 粗召回几十个 → Cross-Encoder 精排出前几个。
"""

import logging
from typing import List

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """基于 sentence-transformers CrossEncoder 的重排器"""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base", batch_size: int = 16, max_length: int = 256):
        """
        Args:
            max_length: 问题+文档拼接后的最大 token 数。计算量随长度增长，
                        子块大多只有几百字，截短到 256 对精度影响很小、速度明显更快
        """
        logger.info(f"正在加载重排模型: {model_name}")
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = CrossEncoder(model_name, device="cpu", max_length=max_length)
        logger.info("重排模型加载完成")

    @staticmethod
    def _doc_text(doc: Document) -> str:
        # 很多子块（如“## 计算”）正文里没有菜名，拼上菜名，模型才知道这块属于哪道菜
        dish = doc.metadata.get("dish_name", "")
        return f"{dish}\n{doc.page_content}" if dish else doc.page_content

    def rerank(self, query: str, docs: List[Document]) -> List[float]:
        """返回每个文档与查询的相关性分数（越大越相关），顺序与输入一致"""
        if not docs:
            return []
        pairs = [(query, self._doc_text(doc)) for doc in docs]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return [float(s) for s in scores]
