"""用本地模拟回答验证 Streamlit 交互，不加载模型或调用外部服务。"""

from pathlib import Path
from unittest.mock import Mock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from rag_modules.generation_integration import RequestStats


def response(question, result):
    analysis = {
        "question": question,
        "corrected_query": question,
        "rewritten_query": question,
        "route": "detail",
        "filters": {},
        "degraded": False,
        "reranked": False,
        "refused": isinstance(result, str),
        "stats": RequestStats(),
    }
    return result, [], analysis


@pytest.fixture
def chat(monkeypatch):
    rag = Mock()
    rag.data_module.get_statistics.return_value = {}
    rag.retrieval_module.reranker = None
    monkeypatch.setattr("main.RecipeRAGSystem", lambda: rag)
    st.cache_resource.clear()
    try:
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15).run()
        assert not app.exception
        yield app, rag.ask_question
    finally:
        st.cache_resource.clear()


def assert_ready(app):
    assert not app.exception
    assert "pending_question" not in app.session_state
    assert len(app.sidebar.button) == 5
    assert all(not button.disabled for button in app.sidebar.button)
    assert not app.toggle[0].disabled
    assert not app.chat_input[0].disabled


def test_stream_toggle_followup_and_new_chat(chat):
    app, ask = chat
    ask.side_effect = [
        response("怎么炒蛋", iter(["打散", "鸡蛋"])),
        response("没有鸡蛋呢", "没有找到相关食谱"),
    ]
    app.chat_input[0].set_value(" 怎么炒蛋 ").run()
    assert_ready(app)
    assert len(app.expander) == 1
    app.toggle[0].set_value(False).run()
    assert ask.call_count == 1
    app.chat_input[0].set_value("没有鸡蛋呢").run()
    assert_ready(app)
    assert not app.toggle[0].value
    assert ask.call_args.kwargs["history"] == [
        {"role": "user", "content": "怎么炒蛋"},
        {"role": "assistant", "content": "打散鸡蛋"},
    ]
    app.sidebar.button[0].click().run()
    assert_ready(app)
    assert not app.session_state.messages
    assert not app.chat_message
    assert ask.call_count == 2


def test_failed_stream_can_retry_without_duplicate_question(chat):
    app, ask = chat

    def broken_stream():
        yield "半截回答"
        raise RuntimeError("流式输出中断")

    ask.side_effect = [response("早餐", broken_stream()), response("早餐", iter(["煮粥"]))]
    app.chat_input[0].set_value("早餐").run()
    assert_ready(app)
    assert app.error
    app.button(key="retry_last").click().run()
    assert_ready(app)
    assert not app.error
    assert ask.call_args.kwargs["history"] == []
    assert [msg["content"] for msg in app.session_state.messages] == ["早餐", "煮粥"]


def test_blank_input_and_shortcut_after_interruption(chat):
    app, ask = chat
    app.chat_input[0].set_value("   ").run()
    assert_ready(app)
    ask.assert_not_called()
    app.session_state.messages = [{"role": "user", "content": "未完成的问题"}]
    app.run()
    assert_ready(app)
    assert app.button(key="retry_last")
    ask.return_value = response("快捷提问", iter(["早餐建议"]))
    app.sidebar.button[1].click().run()
    assert_ready(app)
    assert ask.call_args.kwargs["history"] == []
    assert app.session_state.messages[-1]["content"] == "早餐建议"
