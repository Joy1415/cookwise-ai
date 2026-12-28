"""
索引构建模块
"""

import hashlib
import json
import logging
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from config import resolve_model

logger = logging.getLogger(__name__)

MANIFEST_FILE = "manifest.json"


class IndexConstructionModule:
    """索引构建模块 - 负责向量化和索引构建"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", index_save_path: str = "./vector_index"):
        """
        初始化索引构建模块

        Args:
            model_name: 嵌入模型名称
            index_save_path: 索引保存路径
        """
        self.model_name = model_name
        self.index_save_path = index_save_path
        self.embeddings: HuggingFaceEmbeddings
        self.vectorstore: FAISS | None = None
        self.setup_embeddings()

    def setup_embeddings(self):
        """初始化嵌入模型"""
        logger.info(f"正在初始化嵌入模型: {self.model_name}")

        self.embeddings = HuggingFaceEmbeddings(
            model_name=resolve_model(self.model_name),
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        logger.info("嵌入模型初始化完成")

    def compute_fingerprint(self, chunks: list[Document]) -> str:
        """
        计算索引指纹：嵌入模型名 + 每个块的ID和正文。

        数据、分块策略或嵌入模型任何一项变化，指纹都会变，缓存的索引随之失效。
        """
        digest = hashlib.md5(self.model_name.encode("utf-8"))
        for chunk in chunks:
            digest.update(chunk.metadata.get("chunk_id", "").encode("utf-8"))
            digest.update(chunk.page_content.encode("utf-8"))
        return digest.hexdigest()

    def build_vector_index(self, chunks: list[Document]) -> FAISS:
        """
        构建向量索引

        Args:
            chunks: 文档块列表

        Returns:
            FAISS向量存储对象
        """
        logger.info("正在构建FAISS向量索引...")

        if not chunks:
            raise ValueError("文档块列表不能为空")

        # 构建FAISS向量存储，用 chunk_id 作为文档ID，便于之后按ID增删
        self.vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            ids=[chunk.metadata["chunk_id"] for chunk in chunks],
        )

        logger.info(f"向量索引构建完成，包含 {len(chunks)} 个向量")
        return self.vectorstore

    def add_documents(self, new_chunks: list[Document]):
        """
        向现有索引添加新文档

        Args:
            new_chunks: 新的文档块列表
        """
        if not self.vectorstore:
            raise ValueError("请先构建向量索引")

        logger.info(f"正在添加 {len(new_chunks)} 个新文档到索引...")
        self.vectorstore.add_documents(new_chunks)
        logger.info("新文档添加完成")

    def save_index(self, fingerprint: str | None = None):
        """
        保存向量索引到配置的路径，并写入 manifest 记录索引来源

        Args:
            fingerprint: compute_fingerprint 的结果
        """
        if not self.vectorstore:
            raise ValueError("请先构建向量索引")

        # 确保保存目录存在
        save_dir = Path(self.index_save_path)
        save_dir.mkdir(parents=True, exist_ok=True)

        self.vectorstore.save_local(self.index_save_path)
        manifest = {
            "embedding_model": self.model_name,
            "fingerprint": fingerprint,
            "num_vectors": self.vectorstore.index.ntotal,
        }
        (save_dir / MANIFEST_FILE).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"向量索引已保存到: {self.index_save_path}")

    def load_index(self, expected_fingerprint: str | None = None):
        """
        从配置的路径加载向量索引

        Args:
            expected_fingerprint: 期望的索引指纹；与 manifest 不一致时视为缓存失效

        Returns:
            加载的向量存储对象，如果不存在、已失效或加载失败返回None
        """
        if not self.embeddings:
            self.setup_embeddings()

        save_dir = Path(self.index_save_path)
        if not save_dir.exists():
            logger.info(f"索引路径不存在: {self.index_save_path}，将构建新索引")
            return None

        if expected_fingerprint is not None:
            manifest_path = save_dir / MANIFEST_FILE
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                logger.warning("索引 manifest 无法读取，将重建索引: %s", exc)
                return None
            if not isinstance(manifest, dict):
                logger.warning("索引 manifest 格式错误，将重建索引")
                return None
            if manifest.get("embedding_model") != self.model_name:
                logger.info(f"嵌入模型已变更（{manifest.get('embedding_model')} → {self.model_name}），将重建索引")
                return None
            if manifest.get("fingerprint") != expected_fingerprint:
                logger.info("数据或分块结果已变更，将重建索引")
                return None

        try:
            # FAISS 的 docstore 用 pickle 保存，pickle 反序列化可以执行任意代码，
            # 所以只能加载自己生成的索引文件，不要加载来路不明的文件
            loaded = FAISS.load_local(self.index_save_path, self.embeddings, allow_dangerous_deserialization=True)
            if expected_fingerprint is not None and loaded.index.ntotal != manifest.get("num_vectors"):
                logger.warning("索引向量数与 manifest 不符，将重建索引")
                return None
            self.vectorstore = loaded
            logger.info(f"向量索引已从 {self.index_save_path} 加载")
            return self.vectorstore
        except Exception as e:
            logger.warning(f"加载向量索引失败: {e}，将构建新索引", exc_info=True)
            return None

    def similarity_search(self, query: str, k: int = 5) -> list[Document]:
        """
        相似度搜索

        Args:
            query: 查询文本
            k: 返回结果数量

        Returns:
            相似文档列表
        """
        if not self.vectorstore:
            raise ValueError("请先构建或加载向量索引")

        return self.vectorstore.similarity_search(query, k=k)
