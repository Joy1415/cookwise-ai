import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from api import create_app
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
            "ranking": [],
            "stats": RequestStats(),
        }
        sources = [{"dish_name": "红烧肉", "category": "荤菜", "difficulty": "中等", "preview": "..."}]
        answer = iter(["第一步", "第二步"]) if stream else "完整回答"
        return answer, sources, analysis


def parse_sse(body: str):
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.rag = FakeRAG()
        self.client = TestClient(create_app(self.rag))

    def test_health(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok", "ready": True})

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

    def test_empty_question_rejected(self):
        self.assertEqual(self.client.post("/ask", json={"question": ""}).status_code, 422)


def find_ask_event(output: list[str]) -> dict:
    lines = [line.split(":", 2)[2] for line in output if '"event": "ask"' in line]
    return json.loads(lines[0])


class TestRequestId(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(FakeRAG()))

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


if __name__ == "__main__":
    unittest.main()
