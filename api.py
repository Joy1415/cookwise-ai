"""
CookWise AI - FastAPI 后端

接口：
- GET  /health        健康检查
- GET  /stats         食谱知识库数量，供网页侧栏展示
- POST /ask           一次性返回完整回答（JSON）
- POST /ask/stream    SSE 流式返回：analysis → token × N → done
- GET  /              网页前端（web/index.html），演示前后端分离 + SSE
- GET  /ui/{name}     前端插画（chef / noodles / ingredients）

启动：
    uvicorn api:app --host 0.0.0.0 --port 8000
"""

import json
import logging
import re
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from config import DEFAULT_CONFIG, RAGConfig
from rag_modules.cache import redis_options
from rag_modules.citations import validate_answer
from rag_modules.observability import log_event, request_id_var, setup_logging

logger = logging.getLogger(__name__)

WEB_INDEX = Path(__file__).resolve().parent / "web" / "index.html"
UI_DIR = Path(__file__).resolve().parent / "ui"
UI_ASSETS = {"chef.svg", "noodles.svg", "ingredients.svg"}
# 客户端传来的请求 ID 会原样写进日志，只接受短的安全字符，其余情况重新生成
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,64}")
# 生成时只用最近 6 条、每条前 300 字（见 _format_history），这里只拦恶意的超长请求
MAX_HISTORY_MESSAGES = 20
MAX_MESSAGE_CHARS = 2000


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=MAX_MESSAGE_CHARS)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    history: list[Message] = Field(default_factory=list, max_length=MAX_HISTORY_MESSAGES)

    @field_validator("question")
    @classmethod
    def non_blank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("问题不能为空")
        return value.strip()


def _sse(event: str, data: dict) -> str:
    """
    SSE 报文格式：每条消息由若干 “字段: 值” 行组成，以空行结尾。
    浏览器 EventSource / fetch 读到空行就认为一条消息结束。
    """
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _public_analysis(analysis: dict, sources: list[dict]) -> dict:
    """去掉不可序列化的 stats 对象，只返回前端需要的字段"""
    return {
        "corrected_query": analysis["corrected_query"],
        "rewritten_query": analysis["rewritten_query"],
        "route": analysis["route"],
        "filters": analysis["filters"],
        "degraded": analysis["degraded"],
        "reranked": analysis["reranked"],
        "top_score": analysis["top_score"],
        "refused": analysis["refused"],
        "citations": analysis.get("citations"),
        "ranking": analysis["ranking"][:15],
        "sources": sources,
    }


def _rate_limited(request: Request, exc: Exception) -> Response:
    """429 和其他错误一样用 {"detail": ...} 格式，前端统一显示 detail"""
    return JSONResponse(status_code=429, content={"detail": "请求过于频繁，请稍后再试"})


def create_app(rag=None, config: RAGConfig | None = None) -> FastAPI:
    """
    Args:
        rag: 已初始化的 RecipeRAGSystem；为 None 时在启动阶段创建（测试时可注入假对象）
        config: 限流和启动时创建 RAG 系统使用的配置，默认 DEFAULT_CONFIG
    """
    config = config or DEFAULT_CONFIG

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.rag is None:
            from main import RecipeRAGSystem

            system = RecipeRAGSystem(config)
            system.initialize_system()
            system.build_knowledge_base()
            app.state.rag = system
        yield

    app = FastAPI(title="CookWise AI", version="1.1.0", lifespan=lifespan)
    app.state.rag = rag

    # 每个应用一个计数器，放在模块顶层的话，所有测试会共用同一份计数
    url = config.redis_url.get_secret_value() if config.redis_url else None
    limiter = Limiter(
        key_func=get_remote_address,
        key_prefix=config.redis_prefix,
        storage_uri=url or "memory://",
        storage_options=redis_options(config) if url else {},
        in_memory_fallback_enabled=bool(url),
    )
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limited)

    @app.middleware("http")
    async def add_request_id(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        incoming = request.headers.get("X-Request-ID", "")
        request_id = incoming if REQUEST_ID_PATTERN.fullmatch(incoming) else uuid.uuid4().hex[:12]
        token = request_id_var.set(request_id)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = request_id
        return response

    def _history(req: AskRequest) -> list[dict[str, str]]:
        return [m.model_dump() for m in req.history]

    def _log_ask(req: AskRequest, analysis: dict, sources: list[dict]) -> None:
        log_event(
            logger,
            "ask",
            route=analysis["route"],
            degraded=analysis["degraded"],
            reranked=analysis["reranked"],
            top_score=analysis["top_score"],
            refused=analysis["refused"],
            dishes=[s["dish_name"] for s in sources],
            question_chars=len(req.question),
            history_len=len(req.history),
            **analysis["stats"].to_dict(),
        )

    @app.get("/health")
    def health():
        return {"status": "ok", "ready": app.state.rag is not None}

    @app.get("/stats")
    def stats():
        rag = app.state.rag
        data = getattr(rag, "data_module", None) if rag is not None else None
        summary = data.get_statistics() if data is not None else {}
        return {
            "total_documents": summary.get("total_documents", 0),
            "total_chunks": summary.get("total_chunks", 0),
        }

    # 用普通 def 而不是 async def：ask_question 是同步阻塞调用（LLM 请求、模型推理），
    # FastAPI 会把 def 接口放进线程池执行，不会卡住事件循环
    # 两个问答接口共用同一个 scope，命中缓存也要先消耗额度。
    # slowapi 靠名为 request 的 Request 参数拿客户端 IP
    @app.post("/ask")
    @limiter.shared_limit(config.rate_limit, scope="ask")
    def ask(request: Request, req: AskRequest):
        try:
            answer, sources, analysis = app.state.rag.ask_question(
                req.question, stream=False, return_sources=True, history=_history(req)
            )
        except Exception as exc:
            logger.exception("问答失败")
            # 异常原文可能含文件路径、内部地址、供应商报错，只返回请求 ID，详情查日志
            raise HTTPException(
                status_code=500, detail={"message": "服务内部错误", "request_id": request_id_var.get()}
            ) from exc
        _log_ask(req, analysis, sources)
        return {
            "answer": answer,
            **_public_analysis(analysis, sources),
            "stats": analysis["stats"].to_dict(),
        }

    @app.post("/ask/stream")
    @limiter.shared_limit(config.rate_limit, scope="ask")
    def ask_stream(request: Request, req: AskRequest):
        def events() -> Iterator[str]:
            try:
                result, sources, analysis = app.state.rag.ask_question(
                    req.question, stream=True, return_sources=True, history=_history(req)
                )
                # 先推送检索结果，前端可以在生成回答之前就展示参考食谱
                yield _sse("analysis", _public_analysis(analysis, sources))

                parts = []
                for text in [result] if isinstance(result, str) else result:
                    parts.append(text)
                    yield _sse("token", {"text": text})

                answer = "".join(parts)
                citations = validate_answer(answer, sources, refused=analysis["refused"])
                analysis["citations"] = citations

                _log_ask(req, analysis, sources)
                yield _sse("done", {"answer": answer, "citations": citations, "stats": analysis["stats"].to_dict()})
            except Exception:
                logger.exception("流式问答失败")
                yield _sse("error", {"message": "服务内部错误", "request_id": request_id_var.get()})

        # 同步生成器会被 Starlette 放到线程池里迭代；关闭代理缓冲，保证逐条推送
        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_INDEX)

    @app.get("/ui/{name}", include_in_schema=False)
    def ui_asset(name: str):
        if name not in UI_ASSETS:
            raise HTTPException(status_code=404, detail="Not Found")
        return FileResponse(UI_DIR / name, media_type="image/svg+xml")

    return app


setup_logging(DEFAULT_CONFIG.log_level)
app = create_app()
