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


if __name__ == "__main__":
    unittest.main()
