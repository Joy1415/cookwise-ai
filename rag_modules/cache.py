"""按请求访问 Redis。只存 JSON，锁只合并相同的单轮问答，不影响其他问题。"""

import hashlib
import json
import logging
import time
from typing import Any

from pydantic import BaseModel, ValidationError
from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.lock import Lock
from redis.retry import Retry

from config import RAGConfig
from rag_modules.generation_integration import ANALYSIS_PROMPT, ANSWER_PROMPTS, RequestStats

logger = logging.getLogger(__name__)


def redis_options(config: RAGConfig) -> dict[str, Any]:
    # 请求路径上不做自动重试，尤其不能在响应丢失时重复增加限流计数。
    return {
        "socket_connect_timeout": config.redis_timeout,
        "socket_timeout": config.redis_timeout,
        "retry": Retry(NoBackoff(), 0),
    }


def digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


class Intent(BaseModel):
    standalone_query: str
    route: str
    search_query: str
    filters: dict
    degraded: bool


class Retrieval(BaseModel):
    # 回溯只依赖 parent_id，拒答依赖 rerank_score，无需保存整篇食谱。
    chunks: list[dict]
    ranking: list[dict]


class Answer(BaseModel):
    text: str
    sources: list[dict]
    analysis: dict
    context: str


class SharedCache:
    """每个 RAG 实例复用一个连接池。指纹来自本次实际加载的知识库。"""

    def __init__(self, config: RAGConfig, fingerprint: str, reranked: bool):
        assert config.redis_url
        self.client = Redis.from_url(config.redis_url.get_secret_value(), **redis_options(config))
        self.config = config
        settings = config.to_dict()
        for key in (
            "data_path",
            "index_save_path",
            "log_level",
            "rate_limit",
            "redis_timeout",
            "cache_wait",
            "analysis_ttl",
            "retrieval_ttl",
            "answer_ttl",
        ):
            settings.pop(key)
        prompts = [
            ANALYSIS_PROMPT.model_dump(mode="json"),
            {k: v.model_dump(mode="json") for k, v in ANSWER_PROMPTS.items()},
        ]
        version = digest([settings, fingerprint, reranked, prompts])
        self.prefix = f"{config.redis_prefix}:cache:v1:{version}"
        self.retry_at = 0.0

    def unavailable(self):
        if not self.retry_at:
            logger.warning("Redis 缓存不可用，暂时跳过缓存")
        self.retry_at = time.monotonic() + 2

    def recovered(self):
        if self.retry_at:
            self.retry_at = 0.0
            logger.info("Redis 缓存已恢复")


class CacheRequest:
    """每次请求独立跟踪命中情况与锁的归属；SSE 迭代可能跨线程。"""

    def __init__(self, store: SharedCache | None, stats: RequestStats):
        self.store = store
        self.stats = stats
        self.lock: Lock | None = None
        self.keys: dict[str, str] = {}

    def read(self, layer: str, identity: Any, schema: type[BaseModel]) -> dict | None:
        store = self.store
        if not store or not getattr(store.config, layer + "_ttl"):
            return None
        if store.retry_at > time.monotonic():
            self.stats.cache[layer] = "error"
            return None
        key = f"{store.prefix}:{layer}:{digest(identity)}"
        self.keys[layer] = key
        self.stats.cache[layer] = "miss"
        with self.stats.track("缓存读取 " + layer):
            try:
                raw = store.client.get(key)
                store.recovered()
                if raw is None and layer == "answer":
                    # 首个请求持锁计算。等待者定期查结果，超过预算自行计算且不覆盖持锁者。
                    lock = store.client.lock(key + ":lock", timeout=120, thread_local=False)
                    deadline = time.monotonic() + store.config.cache_wait
                    while raw is None:
                        if lock.acquire(blocking=False):
                            self.lock = lock
                            raw = store.client.get(key)  # 上个持有者可能刚写完并释放
                            break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            self.stats.cache[layer] = "timeout"
                            return None
                        time.sleep(min(0.05, remaining))
                        raw = store.client.get(key)
                if isinstance(raw, (bytes, str)):
                    result = schema.model_validate_json(raw).model_dump()
                    self.stats.cache[layer] = "hit"
                    return result
            except ValidationError:
                logger.warning("忽略格式错误的 %s 缓存", layer)
                # 清除无法使用的旧数据，允许下次请求重新填充。
                try:
                    store.client.delete(key)
                except RedisError:
                    store.unavailable()
                    self.stats.cache[layer] = "error"
            except RedisError:
                store.unavailable()
                self.stats.cache[layer] = "error"
        return None

    def write(self, layer: str, value: dict):
        store = self.store
        if not store or self.stats.cache[layer] != "miss":
            return
        try:
            if layer == "answer" and (self.lock is None or not self.lock.owned()):
                return
            payload = json.dumps(value, ensure_ascii=False, allow_nan=False)
            store.client.set(self.keys[layer], payload, ex=getattr(store.config, layer + "_ttl"))
        except RedisError:
            store.unavailable()
            self.stats.cache[layer] = "error"
        except (ValueError, TypeError):
            logger.warning("跳过无法序列化的 %s 缓存", layer)

    def release(self):
        if self.lock is not None:
            lock, self.lock = self.lock, None
            try:
                lock.release()
            except RedisError:
                logger.warning("未能释放问答锁，等待自动过期")
