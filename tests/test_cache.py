"""普通单元测试无需 Redis。设置 COOKWISE_TEST_REDIS_URL 后额外跑真实集成测试。"""

import asyncio
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from redis import Connection, RedisError

from api import create_app
from config import RAGConfig
from eval.load_test import request_one
from eval.simulated import simulated_system

Q = "红烧肉怎么做"


@pytest.fixture
def system():
    config = RAGConfig(_env_file=None, redis_url="redis://localhost")
    rag = simulated_system(config, delay=0)
    values = {}
    client = MagicMock()
    client.get.side_effect = values.get
    client.set.side_effect = lambda key, value, ex: values.update({key: value})
    rag.cache.client = client
    return rag


def ask(rag, question=Q, **kwargs):
    return rag.ask_question(question, return_sources=True, **kwargs)


def test_answer_hit_stats_and_sources(system):
    answer, sources, info = ask(system)
    tokens, replay_sources, replay = ask(system, stream=True)
    assert "".join(tokens) == answer
    assert sources == replay_sources
    assert replay["stats"] is not info["stats"]
    assert replay["stats"].cache == {"answer": "hit", "analysis": "skip", "retrieval": "skip"}
    assert replay["stats"].to_dict()["total_tokens"] == 0
    assert system.generation_module.calls == {"analysis": 1, "retrieval": 1, "generation": 1}
    assert [call.kwargs["ex"] for call in system.cache.client.set.call_args_list] == [1800, 900, 300]
    assert all(Q not in call.args[0] for call in system.cache.client.set.call_args_list)


def test_lower_layers_and_followups(system):
    system.config.answer_ttl = 0
    ask(system)
    _, _, analysis = ask(system)
    assert analysis["stats"].cache == {"answer": "skip", "analysis": "hit", "retrieval": "hit"}
    system.config.answer_ttl = 300
    answers = []
    for dish in ("红烧肉", "糖醋排骨", "红烧肉"):
        answer, _, info = ask(system, "没有冰糖呢", history=[{"role": "user", "content": dish}])
        answers.append(answer)
        assert info["stats"].cache["answer"] == info["stats"].cache["analysis"] == "skip"
    assert answers[0] != answers[1] and answers[0] == answers[2]
    assert info["stats"].cache["retrieval"] == "hit"


def test_incomplete_or_invalid_stream_never_cached(system):
    tokens, _, _ = ask(system, stream=True)
    next(tokens)
    tokens.close()
    system.cache.client.lock.return_value.release.assert_called_once()
    system.generation_module.stream_answer = lambda *args: iter(["错误【烤鸭】"])
    assert "".join(ask(system, stream=True)[0]) == "错误【烤鸭】"
    assert ask(system)[2]["stats"].cache["answer"] == "miss"


def test_failure_falls_back_and_cache_recovers(system):
    client = system.cache.client
    with patch.object(client, "get", side_effect=RedisError("down")):
        assert "红烧肉" in ask(system)[0]
    assert ask(system)[2]["stats"].cache["answer"] == "error"
    system.cache.retry_at = time.monotonic() - 1
    assert ask(system)[2]["stats"].cache["answer"] == "miss"
    assert ask(system)[2]["stats"].cache["answer"] == "hit"


def test_config_and_index_invalidate_cache(system):
    assert simulated_system(system.config, fingerprint="changed").cache.prefix != system.cache.prefix
    for changes in ({"cache_version": "new"}, {"top_k": 9}, {"llm_model": "another"}, {"refuse_threshold": None}):
        assert simulated_system(system.config.model_copy(update=changes)).cache.prefix != system.cache.prefix
    assert "redis_url" not in system.config.to_dict()


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ('event: token\ndata: {"text":"partial"}\n\n', "incomplete"),
        ("event: error\ndata: {}\n\n", "sse_error"),
    ],
)
def test_stream_http_200_not_always_success(body, status):
    async def scenario():
        transport = httpx.MockTransport(lambda req: httpx.Response(200, text=body))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await request_one(client, Q, True)

    assert asyncio.run(scenario())["status"] == status


@pytest.fixture
def live_config():
    url = os.getenv("COOKWISE_TEST_REDIS_URL")
    if not url:
        pytest.skip("需单独指定测试 Redis")
    return RAGConfig(_env_file=None, redis_url=url, redis_prefix="test-" + uuid.uuid4().hex, rate_limit="2/minute")


def test_redis_shared_quota_and_hit(live_config):
    a, b = [simulated_system(live_config, delay=0) for _ in range(2)]
    with TestClient(create_app(a, live_config)) as x, TestClient(create_app(b, live_config)) as y:
        first = x.post("/ask", json={"question": Q})
        assert first.json()["stats"]["cache"]["answer"] == "miss"
        second = y.post("/ask/stream", json={"question": Q})
        assert "event: done" in second.text and '"answer": "hit"' in second.text
        assert not b.generation_module.calls
        assert y.post("/ask", json={"question": Q}).status_code == 429
        assert x.get("/health").status_code == 200
        assert x.post("/ask/stream", json={"question": Q}).status_code == 429


def test_redis_across_web_cli_and_streamlit(live_config, monkeypatch, capsys):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    web, cli, ui = [simulated_system(live_config, delay=0) for _ in range(3)]
    with TestClient(create_app(web, live_config)) as client:
        assert "event: done" in client.post("/ask/stream", json={"question": Q}).text
    assert web.generation_module.calls["generation"] == 1
    for system in (cli, ui):
        monkeypatch.setattr(system, "initialize_system", lambda: None)
        monkeypatch.setattr(system, "build_knowledge_base", lambda: None)
    inputs = iter([Q, "退出"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    cli.run_interactive()
    assert "模拟回答【红烧肉】" in capsys.readouterr().out
    assert not cli.generation_module.calls
    monkeypatch.setattr("main.RecipeRAGSystem", lambda: ui)
    monkeypatch.setattr(ui.data_module, "get_statistics", dict, raising=False)
    st.cache_resource.clear()
    try:
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15).run()
        app.chat_input[0].set_value(Q).run()
        assert not app.exception and not app.error
        assert app.session_state.messages[-1]["details"]["stats"]["cache"]["answer"] == "hit"
        assert not ui.generation_module.calls
    finally:
        st.cache_resource.clear()


def test_redis_concurrent_fill_and_expiry(live_config):
    live_config.answer_ttl = 1
    a, b = [simulated_system(live_config, delay=0.01) for _ in range(2)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(ask, [a, b] * 4))
    assert sum(r.generation_module.calls["generation"] for r in (a, b)) == 1
    assert len({answer for answer, _, _ in results}) == 1
    time.sleep(1.1)
    assert ask(b)[2]["stats"].cache == {"answer": "miss", "analysis": "hit", "retrieval": "hit"}


def test_redis_disconnect_and_recovery(live_config):
    # 只切断本测试进程的 Redis 连接，不对共享服务器执行停机、清库或暂停。
    a, b = [simulated_system(live_config, delay=0) for _ in range(2)]
    with TestClient(create_app(a, live_config)) as x, TestClient(create_app(b, live_config)) as y:
        with patch.object(Connection, "connect", side_effect=RedisError("offline")):
            first = x.post("/ask", json={"question": Q})
            assert first.json()["stats"]["cache"]["answer"] == "error"
            assert "event: done" in x.post("/ask/stream", json={"question": Q}).text
            assert x.post("/ask", json={"question": Q}).status_code == 429
        # 等待缓存恢复探测和 SlowAPI 的首次后端健康检查。
        time.sleep(2.2)
        assert x.post("/ask", json={"question": Q}).json()["stats"]["cache"]["answer"] == "miss"
        assert y.post("/ask", json={"question": Q}).json()["stats"]["cache"]["answer"] == "hit"
        assert y.post("/ask", json={"question": Q}).status_code == 429
