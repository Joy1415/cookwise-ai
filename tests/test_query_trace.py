"""使用固定召回结果测试检索记录，不访问网络或下载模型。"""

import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from config import RAGConfig
from main import RecipeRAGSystem
from rag_modules import DataPreparationModule, GenerationIntegrationModule, RetrievalOptimizationModule


def recipe(name, category, text):
    return Document(page_content=text, metadata={
        "dish_name": name, "category": category, "difficulty": "简单",
        "parent_id": name, "chunk_index": 0, "二级标题": "操作",
        "source": str(Path.cwd() / f"{name}.md"),
    })


class TestQueryTrace(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, DEEPSEEK_API_KEY="offline"):
            self.rag = RecipeRAGSystem(RAGConfig(data_path=str(Path.cwd())))
        self.veg = recipe("炒青菜", "素菜", "洗净后翻炒")
        self.meat = recipe("炒肉", "荤菜", "切片后翻炒")
        self.rag.data_module = DataPreparationModule(self.rag.config.data_path)
        self.rag.data_module.documents = [self.veg, self.meat]
        with patch.object(RetrievalOptimizationModule, "setup_retrievers"):
            self.search = RetrievalOptimizationModule(None, [])
        self.search.vector_retriever = Mock()
        self.search.vector_retriever.invoke.return_value = [self.meat, self.veg]
        self.search.bm25_retriever = Mock()
        self.search.bm25_retriever.invoke.return_value = [self.veg.model_copy(deep=True)]
        self.rag.retrieval_module = self.search
        with patch.object(GenerationIntegrationModule, "setup_llm"):
            self.gen = GenerationIntegrationModule()
        self.gen.analyze_query_intent = Mock(return_value={
            "route": "list", "corrected_query": "简单的素菜", "filters": {"category": "素菜"},
        })
        self.gen.query_rewrite = Mock(return_value="炒青菜 步骤")
        self.rag.generation_module = self.gen

    def test_list_ranks_filters_and_source(self):
        answer, trace = self.rag.ask_with_trace("简单的素材", stream=True)
        self.assertIn("炒青菜", answer)
        self.assertEqual(trace.corrected_query, "简单的素菜")
        self.assertEqual(trace.filters, {"difficulty": "简单", "category": "素菜"})
        self.gen.query_rewrite.assert_not_called()
        self.search.vector_retriever.invoke.assert_called_once_with("简单的素菜")
        self.search.bm25_retriever.invoke.assert_called_once_with("简单的素菜")
        first, second = trace.ranking
        self.assertEqual((first.vector_rank, first.bm25_rank), (2, 1))
        self.assertAlmostEqual(first.score, 1 / 62 + 1 / 61)
        self.assertEqual((first.outcome, second.outcome), ("入选", "条件不符"))
        self.assertEqual(trace.sources[0].path, "炒青菜.md")
        self.assertEqual(trace.sources[0].excerpts, ["洗净后翻炒"])
        self.assertNotIn("rrf_score", self.veg.metadata)
        self.assertNotIn("rrf_score", self.search.bm25_retriever.invoke.return_value[0].metadata)

    def test_stream_timing_and_context_limit(self):
        self.gen.analyze_query_intent.return_value = {
            "route": "detail", "corrected_query": "怎么炒青菜", "filters": {},
        }
        self.meat.page_content = "肉" * 2100
        self.gen.generate_step_by_step_answer_stream = Mock(return_value=iter(["洗净", "翻炒"]))
        answer, trace = self.rag.ask_with_trace("怎么炒青菜", stream=True)
        self.assertNotIn("流式回答", trace.timings_ms)
        self.assertEqual("".join(answer), "洗净翻炒")
        self.assertIn("流式回答", trace.timings_ms)
        self.assertEqual(trace.rewritten_query, "炒青菜 步骤")
        self.assertEqual([s.dish for s in trace.sources], ["炒青菜"])
        self.assertIn("长度限制", trace.notice)
        self.gen.generate_step_by_step_answer_stream.assert_called_once_with("怎么炒青菜", [self.veg])

    def test_no_results_do_not_reuse_previous_sources(self):
        _, first = self.rag.ask_with_trace("简单的素菜")
        self.gen.analyze_query_intent.return_value["filters"] = {"category": "汤品"}
        answer, second = self.rag.ask_with_trace("汤品")
        self.assertIn("没有找到", answer)
        self.assertTrue(second.ranking)
        self.assertFalse(second.sources)
        self.assertTrue(first.sources)
        self.assertEqual(first.filters["category"], "素菜")
        self.search.vector_retriever.invoke.return_value = []
        self.search.bm25_retriever.invoke.return_value = []
        _, empty = self.rag.ask_with_trace("汤品")
        self.assertFalse(empty.ranking)
        self.assertNotEqual(second.notice, empty.notice)

    def test_same_text_from_different_recipes_keeps_both_sources(self):
        self.meat.page_content = self.veg.page_content
        results = self.search.hybrid_search("翻炒")
        self.assertEqual([d.metadata["dish_name"] for d in results], ["炒青菜", "炒肉"])

    def test_legacy_answer_interface(self):
        self.gen.analyze_query_intent.return_value["route"] = "general"
        self.gen.generate_basic_answer = Mock(return_value="普通回答")
        self.assertEqual(self.rag.ask_question("青菜"), "普通回答")

    def test_streamlit_history_renders_without_new_search(self):
        from streamlit.testing.v1 import AppTest

        self.rag.initialize_system = Mock()
        self.rag.build_knowledge_base = Mock()
        with patch("main.RecipeRAGSystem", return_value=self.rag):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
            app.chat_input[0].set_value("简单的素材").run()
            self.assertFalse(app.exception)
            self.assertIn("炒青菜", app.expander[0].label)
            self.assertEqual(app.dataframe[0].value["筛选"].tolist(), ["入选", "条件不符"])
            self.assertIn("整理推荐", app.dataframe[1].value["阶段"].tolist())
            self.assertAlmostEqual(app.dataframe[1].value["占比"].sum(), 100)
            app.run()
            self.assertEqual(len(app.expander), 2)
            self.search.vector_retriever.invoke.assert_called_once()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.expander)
