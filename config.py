"""
RAG 系统配置

默认值写在类里；环境变量（前缀 COOKWISE_）和项目根目录的 .env 可以覆盖。
例如 COOKWISE_TOP_K=5 会把 top_k 改成 5。
"""

from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


def resolve_model(name: str) -> str:
    """models/ 下有同名本地模型（见 scripts/download_models.py）时用本地路径，否则用 HuggingFace 模型名"""
    local = MODELS_DIR / name.split("/")[-1]
    return str(local) if (local / "config.json").exists() else name


class RAGConfig(BaseSettings):
    """RAG 系统配置"""

    model_config = SettingsConfigDict(
        env_prefix="COOKWISE_",
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 密钥：沿用通用的变量名 DEEPSEEK_API_KEY，不加前缀
    deepseek_api_key: SecretStr | None = Field(default=None, validation_alias="DEEPSEEK_API_KEY")

    # 路径配置
    data_path: str = str(BASE_DIR / "data" / "cook")
    index_save_path: str = str(BASE_DIR / "vector_index")

    # 模型配置
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    llm_model: str = "deepseek-flash"
    llm_base_url: str = "https://api.deepseek.com"
    llm_timeout: float = 60.0
    llm_max_retries: int = 2

    # 检索配置
    top_k: int = 3
    # 推荐类查询交给 LLM 挑选的候选菜品数（按食谱去重）
    list_top_k: int = 5
    # 每一路（向量 / BM25）召回的候选块数
    candidate_k: int = 20

    # 重排配置：RRF 之后用 Cross-Encoder 精排前 rerank_candidates 个块
    # 候选数取值依据见 eval/rerank_sweep.md（CPU 上 5 个候选效果最好、耗时约 0.8 秒）
    use_rerank: bool = True
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_candidates: int = 5
    rerank_max_length: int = 256

    # 生成配置
    temperature: float = 0.1
    max_tokens: int = 2048
    # 传给 LLM 的食谱上下文最大字符数
    max_context_length: int = 4000

    # 日志级别：DEBUG / INFO / WARNING / ERROR
    log_level: str = "INFO"

    # API 鉴权：设置后，/ask、/ask/stream 必须带 X-API-Key 请求头
    api_key: SecretStr | None = None
    # 限流规则，格式见 slowapi 文档，例如 "10/minute"
    rate_limit: str = "10/minute"

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "RAGConfig":
        """从字典创建配置对象"""
        return cls(**config_dict)

    def to_dict(self) -> dict[str, Any]:
        """转换为字典（不含密钥）"""
        return self.model_dump(exclude={"deepseek_api_key", "api_key"})


# 默认配置实例
DEFAULT_CONFIG = RAGConfig()
