import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from pydantic import SecretStr

from rag_modules.generation_integration import GenerationIntegrationModule, QueryAnalysis, RequestStats, prepare_context

CATEGORIES = ["荤菜", "素菜"]
DIFFICULTIES = ["简单", "中等"]


def make_module(max_context_length: int = 4000) -> GenerationIntegrationModule:
    """跳过 setup_llm，不需要 API Key 也不发网络请求"""
    module = GenerationIntegrationModule.__new__(GenerationIntegrationModule)
    module.max_context_length = max_context_length
    module.llm = MagicMock()
    module.analyzer = MagicMock()
    return module


def recipe(name: str, length: int) -> Document:
    return Document(page_content="步" * length, metadata={"dish_name": name, "category": "素菜", "difficulty": "简单"})


class TestBuildContext(unittest.TestCase):
    def test_oversized_first_doc_is_truncated_not_dropped(self):
        context = make_module(max_context_length=100)._build_context([recipe("长食谱", 500)])
        self.assertIn("长食谱", context)
        self.assertIn("已截断", context)
        self.assertLessEqual(len(context), 100)

    def test_stops_before_doc_that_exceeds_budget(self):
        context = make_module(max_context_length=200)._build_context([recipe("A", 100), recipe("B", 150)])
        self.assertIn("A", context)
        self.assertNotIn("食谱 2：B", context)

    def test_brief_context_respects_total_budget(self):
        docs = [full_recipe(name) for name in ["A", "B", "C", "D", "E"]]
        context, used = prepare_context(docs, "recommend", 150)
        self.assertLessEqual(len(context), 150)
        self.assertLess(len(used), len(docs))
        for doc in used:
            self.assertIn(doc.metadata["dish_name"], context)

    def test_empty_docs(self):
        self.assertEqual(make_module()._build_context([]), "暂无相关食谱信息。")


def full_recipe(name: str) -> Document:
    content = f"# {name}的做法\n\n{name}是一道家常素菜。\n\n预估烹饪难度：★★\n\n## 操作\n\n" + "步骤" * 1000
    return Document(page_content=content, metadata={"dish_name": name, "category": "素菜", "difficulty": "简单"})


class TestRecommendContext(unittest.TestCase):
    def test_every_candidate_kept_with_intro_only(self):
        # 5 篇整食谱远超 max_context_length，简介模式下每道菜都要在
        docs = [full_recipe(name) for name in ["A", "B", "C", "D", "E"]]
        _, inputs = make_module(max_context_length=500)._answer_inputs("推荐几个素菜", docs, "recommend")
        context = inputs["context"]
        for i, name in enumerate(["A", "B", "C", "D", "E"], 1):
            self.assertIn(f"菜品 {i}：{name}", context)
            self.assertNotIn("【", context)
            self.assertIn(f"{name}是一道家常素菜", context)
        self.assertNotIn("步骤", context)

    def test_other_modes_use_full_recipe(self):
        _, inputs = make_module()._answer_inputs("A怎么做", [full_recipe("A")], "step_by_step")
        self.assertIn("步骤", inputs["context"])


class TestAnalyzeQuery(unittest.TestCase):
    def test_structured_result_is_validated_and_usage_recorded(self):
        module = make_module()
        module.analyzer.invoke.return_value = {
            "raw": AIMessage(content="{}", usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}),
            "parsed": QueryAnalysis(
                standalone_query="推荐几个简单的素菜",
                route="list",
                search_query="简单素菜推荐",
                category="素菜",
                difficulty="超级简单",  # 不在候选列表里，应被丢弃
            ),
            "parsing_error": None,
        }
        stats = RequestStats()
        result = module.analyze_query("推荐几个简单的素材", CATEGORIES, DIFFICULTIES, stats=stats)

        self.assertEqual(result["route"], "list")
        self.assertEqual(result["standalone_query"], "推荐几个简单的素菜")
        self.assertEqual(result["search_query"], "简单素菜推荐")
        self.assertEqual(result["filters"], {"category": "素菜"})
        self.assertFalse(result["degraded"])
        self.assertEqual(stats.to_dict()["total_tokens"], 15)

    def test_falls_back_when_structured_output_fails(self):
        module = make_module()
        module.analyzer.invoke.side_effect = ValueError("bad json")
        module.query_router = MagicMock(return_value="detail")
        module.clarify_followup = MagicMock(return_value="红烧肉没有冰糖怎么办")

        history = [{"role": "user", "content": "红烧肉怎么做"}]
        result = module.analyze_query("没有冰糖怎么办", CATEGORIES, DIFFICULTIES, history=history)

        self.assertTrue(result["degraded"])
        self.assertEqual(result["route"], "detail")
        self.assertEqual(result["standalone_query"], "红烧肉没有冰糖怎么办")
        self.assertEqual(result["filters"], {})
        module.query_router.assert_called_once_with("红烧肉没有冰糖怎么办")


class TestSetupLLM(unittest.TestCase):
    @patch("rag_modules.generation_integration.ChatOpenAI")
    def test_llm_receives_configured_connection_settings(self, chat_openai):
        GenerationIntegrationModule(
            api_key=SecretStr("sk-test"), base_url="http://example.test", timeout=12, max_retries=1
        )
        kwargs = chat_openai.call_args.kwargs
        self.assertEqual(kwargs["base_url"], "http://example.test")
        self.assertEqual(kwargs["timeout"], 12)
        self.assertEqual(kwargs["max_retries"], 1)
        self.assertEqual(kwargs["api_key"].get_secret_value(), "sk-test")

    @patch("rag_modules.generation_integration.ChatOpenAI")
    def test_empty_api_key_is_rejected(self, chat_openai):
        with self.assertRaises(ValueError):
            GenerationIntegrationModule(api_key=SecretStr(""), base_url="http://example.test")
        chat_openai.assert_not_called()


class TestRequestStats(unittest.TestCase):
    def test_track_records_time_and_tokens(self):
        stats = RequestStats()
        with stats.track("生成回答") as record:
            RequestStats.add_usage(record, {"input_tokens": 3, "output_tokens": 4})
        RequestStats.add_usage(record, None)
        summary = stats.to_dict()
        self.assertEqual(summary["stages"][0]["stage"], "生成回答")
        self.assertEqual(summary["total_tokens"], 7)


if __name__ == "__main__":
    unittest.main()
