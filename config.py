"""
RAG系统配置文件
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Any

BASE_DIR = Path(__file__).resolve().parent

@dataclass
class RAGConfig:
    """RAG系统配置类"""

    # 路径配置
    data_path: str = str(BASE_DIR / "data" / "cook")
    index_save_path: str = str(BASE_DIR / "vector_index")

    # 模型配置
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    llm_model: str = "deepseek-flash"

    # 检索配置
    top_k: int = 3
    # 列表/推荐类查询返回的菜品数（按食谱去重）
    list_top_k: int = 5
    # 每一路（向量 / BM25）召回的候选块数
    candidate_k: int = 20

    # 生成配置
    temperature: float = 0.1
    max_tokens: int = 2048
    # 传给 LLM 的食谱上下文最大字符数
    max_context_length: int = 4000

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'RAGConfig':
        """从字典创建配置对象"""
        return cls(**config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)

# 默认配置实例
DEFAULT_CONFIG = RAGConfig()
