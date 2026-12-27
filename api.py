"""
CookWise AI - FastAPI 后端

接口：
- GET  /health        健康检查
- POST /ask           一次性返回完整回答（JSON）
- POST /ask/stream    SSE 流式返回：analysis → token × N → done
- GET  /              简单的网页前端（web/index.html），演示前后端分离 + SSE

启动：
    uvicorn api:app --host 0.0.0.0 --port 8000
"""

import json
import logging
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

WEB_INDEX = Path(__file__).resolve().parent / "web" / "index.html"


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    history: list[Message] = Field(default_factory=list)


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
        "ranking": analysis["ranking"][:15],
        "sources": sources,
    }


def create_app(rag=None) -> FastAPI:
    """
    Args:
        rag: 已初始化的 RecipeRAGSystem；为 None 时在启动阶段创建（测试时可注入假对象）
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.rag is None:
            from main import RecipeRAGSystem

            system = RecipeRAGSystem()
            system.initialize_system()
            system.build_knowledge_base()
            app.state.rag = system
        yield

    app = FastAPI(title="CookWise AI", version="1.1.0", lifespan=lifespan)
    app.state.rag = rag

    def _history(req: AskRequest) -> list[dict[str, str]]:
        return [m.model_dump() for m in req.history]

    @app.get("/health")
    def health():
        return {"status": "ok", "ready": app.state.rag is not None}

    # 用普通 def 而不是 async def：ask_question 是同步阻塞调用（LLM 请求、模型推理），
    # FastAPI 会把 def 接口放进线程池执行，不会卡住事件循环
    @app.post("/ask")
    def ask(req: AskRequest):
        try:
            answer, sources, analysis = app.state.rag.ask_question(
                req.question, stream=False, return_sources=True, history=_history(req)
            )
        except Exception as exc:
            logger.exception("问答失败")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {
            "answer": answer,
            **_public_analysis(analysis, sources),
            "stats": analysis["stats"].to_dict(),
        }

    @app.post("/ask/stream")
    def ask_stream(req: AskRequest):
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

                yield _sse("done", {"answer": "".join(parts), "stats": analysis["stats"].to_dict()})
            except Exception as exc:
                logger.exception("流式问答失败")
                yield _sse("error", {"message": str(exc)})

        # 同步生成器会被 Starlette 放到线程池里迭代；关闭代理缓冲，保证逐条推送
        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_INDEX)

    return app


app = create_app()
