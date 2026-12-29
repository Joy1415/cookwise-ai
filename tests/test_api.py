import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from api import MAX_HISTORY_MESSAGES, MAX_MESSAGE_CHARS, create_app
from config import RAGConfig
from rag_modules.generation_integration import RequestStats


class FakeRAG:
    """替代真实 RAG 系统：不加载模型、不调用 LLM"""

    def __init__(self):
        self.calls = []

    def ask_question(self, question, stream=False, return_sources=False, history=None):
        self.calls.append({"question": question, "stream": stream, "history": history})
        analysis = {
            "corrected_query": question,
            "rewritten_query": question,
            "route": "detail",
            "filters": {},
            "degraded": False,
            "reranked": False,
            "top_score": None,
            "refused": False,
            "citations": None,
            "ranking": [],
            "stats": RequestStats(),
        }
        sources = [{"dish_name": "红烧肉", "category": "荤菜", "difficulty": "中等", "preview": "..."}]
        answer = iter(["第一步", "第二步"]) if stream else "完整回答"
        return answer, sources, analysis


class FailingRAG:
    def ask_question(self, *args, **kwargs):
        raise RuntimeError("C:\\secret\\path 连接失败")


def make_client(rag=None, **config_fields) -> TestClient:
    # _env_file=None：不读本机 .env，限流等配置只看测试自己传入的值
    config = RAGConfig(_env_file=None, redis_url=None, **config_fields)
    return TestClient(create_app(rag or FakeRAG(), config))


def parse_sse(body: str):
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.rag = FakeRAG()
        self.client = make_client(self.rag)

    def test_health(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok", "ready": True})

    def test_index_and_ui_assets(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("今天吃", page.text)
        self.assertEqual(self.client.get("/ui/chef.svg").status_code, 200)
        self.assertEqual(self.client.get("/ui/secret.txt").status_code, 404)
        self.assertEqual(self.client.get("/stats").json(), {"total_documents": 0, "total_chunks": 0})

    def test_ask_returns_answer_sources_and_stats(self):
        resp = self.client.post(
            "/ask",
            json={
                "question": "红烧肉怎么做",
                "history": [{"role": "user", "content": "你好"}],
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["answer"], "完整回答")
        self.assertEqual(body["sources"][0]["dish_name"], "红烧肉")
        self.assertIn("stats", body)
        self.assertEqual(self.rag.calls[0]["history"], [{"role": "user", "content": "你好"}])

    def test_stream_emits_analysis_tokens_then_done(self):
        resp = self.client.post("/ask/stream", json={"question": "红烧肉怎么做"})
        self.assertTrue(resp.headers["content-type"].startswith("text/event-stream"))
        events = parse_sse(resp.text)
        self.assertEqual([e for e, _ in events], ["analysis", "token", "token", "done"])
        self.assertEqual(events[-1][1]["answer"], "第一步第二步")
        self.assertEqual(events[-1][1]["citations"]["cited"], [])

    def test_stream_done_reports_invalid_citation(self):
        def ask_question(question, stream=False, return_sources=False, history=None):
            _, sources, analysis = FakeRAG().ask_question(question, stream, return_sources, history)
            return iter(["先切丁【宫保鸡丁】"]), sources, analysis

        self.rag.ask_question = ask_question
        events = parse_sse(self.client.post("/ask/stream", json={"question": "红烧肉怎么做"}).text)
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(events[-1][1]["citations"]["invalid"], ["宫保鸡丁"])

    def test_stream_empty_answer_is_an_error(self):
        def ask_question(question, stream=False, return_sources=False, history=None):
            _, sources, analysis = FakeRAG().ask_question(question, stream, return_sources, history)
            return iter([]), sources, analysis

        self.rag.ask_question = ask_question
        with self.assertLogs("api", level="ERROR"):
            events = parse_sse(self.client.post("/ask/stream", json={"question": "红烧肉怎么做"}).text)
        self.assertEqual(events[-1][0], "error")

    def test_empty_question_rejected(self):
        self.assertEqual(self.client.post("/ask", json={"question": ""}).status_code, 422)

    def test_blank_question_rejected(self):
        self.assertEqual(self.client.post("/ask", json={"question": "   "}).status_code, 422)


def find_ask_event(output: list[str]) -> dict:
    lines = [line.split(":", 2)[2] for line in output if '"event": "ask"' in line]
    return json.loads(lines[0])


class TestRequestId(unittest.TestCase):
    def setUp(self):
        self.client = make_client()

    def test_generates_request_id(self):
        resp = self.client.get("/health")
        self.assertEqual(len(resp.headers["X-Request-ID"]), 12)

    def test_echoes_client_request_id(self):
        resp = self.client.get("/health", headers={"X-Request-ID": "abc123"})
        self.assertEqual(resp.headers["X-Request-ID"], "abc123")

    def test_replaces_invalid_request_id(self):
        resp = self.client.get("/health", headers={"X-Request-ID": "a b" * 50})
        self.assertEqual(len(resp.headers["X-Request-ID"]), 12)

    def test_ask_writes_json_event(self):
        with self.assertLogs("api", level="INFO") as cm:
            resp = self.client.post("/ask", json={"question": "红烧肉怎么做"})
        event = find_ask_event(cm.output)
        self.assertEqual(event["request_id"], resp.headers["X-Request-ID"])
        self.assertEqual(event["route"], "detail")
        self.assertEqual(event["dishes"], ["红烧肉"])
        self.assertIn("total_seconds", event)

    def test_stream_event_keeps_request_id(self):
        with self.assertLogs("api", level="INFO") as cm:
            resp = self.client.post("/ask/stream", json={"question": "红烧肉怎么做"})
        event = find_ask_event(cm.output)
        self.assertEqual(event["request_id"], resp.headers["X-Request-ID"])


class TestInputLimits(unittest.TestCase):
    def setUp(self):
        self.client = make_client()

    def test_too_many_history_messages_rejected(self):
        history = [{"role": "user", "content": "你好"}] * (MAX_HISTORY_MESSAGES + 1)
        resp = self.client.post("/ask", json={"question": "红烧肉怎么做", "history": history})
        self.assertEqual(resp.status_code, 422)

    def test_too_long_history_message_rejected(self):
        history = [{"role": "assistant", "content": "字" * (MAX_MESSAGE_CHARS + 1)}]
        resp = self.client.post("/ask", json={"question": "红烧肉怎么做", "history": history})
        self.assertEqual(resp.status_code, 422)


class TestRateLimit(unittest.TestCase):
    def test_endpoints_share_one_quota(self):
        client = make_client(rate_limit="2/minute")
        for path, status in [("/ask", 200), ("/ask/stream", 200), ("/ask", 429)]:
            assert client.post(path, json={"question": "红烧肉"}).status_code == status
        assert client.get("/health").status_code == 200

    def test_third_request_in_a_minute_is_limited(self):
        client = make_client(rate_limit="2/minute")
        responses = [client.post("/ask", json={"question": "红烧肉怎么做"}) for _ in range(3)]
        self.assertEqual([r.status_code for r in responses], [200, 200, 429])
        self.assertEqual(responses[-1].json()["detail"], "请求过于频繁，请稍后再试")


class TestErrorsDoNotLeak(unittest.TestCase):
    def setUp(self):
        self.client = make_client(FailingRAG())

    def test_ask_error_hides_details(self):
        with self.assertLogs("api", level="ERROR"):
            resp = self.client.post("/ask", json={"question": "红烧肉怎么做"})
        self.assertEqual(resp.status_code, 500)
        self.assertNotIn("secret", resp.text)
        self.assertEqual(resp.json()["detail"]["request_id"], resp.headers["X-Request-ID"])

    def test_stream_error_hides_details(self):
        with self.assertLogs("api", level="ERROR"):
            resp = self.client.post("/ask/stream", json={"question": "红烧肉怎么做"})
        self.assertNotIn("secret", resp.text)
        event, data = parse_sse(resp.text)[-1]
        self.assertEqual(event, "error")
        self.assertEqual(data["request_id"], resp.headers["X-Request-ID"])


if __name__ == "__main__":
    unittest.main()
