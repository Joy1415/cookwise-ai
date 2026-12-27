"""日志配置：请求 ID 和结构化事件日志"""

import json
import logging
from contextvars import ContextVar
from typing import Any

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    """给每条日志记录加上当前请求 ID"""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def setup_logging(level: str = "INFO") -> None:
    """在程序入口调用一次；库代码只用 logging.getLogger(__name__)"""
    handler = logging.StreamHandler()
    handler.addFilter(RequestIdFilter())
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())


def log_event(logger: logging.Logger, event: str, **fields: Any) -> None:
    """写一行 JSON，方便用工具按字段检索"""
    payload = {"event": event, "request_id": request_id_var.get(), **fields}
    logger.info(json.dumps(payload, ensure_ascii=False, default=str))
