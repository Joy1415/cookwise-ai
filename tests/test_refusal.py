import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document

from config import RAGConfig
from main import REFUSE_ANSWER, RecipeRAGSystem

THRESHOLD = 0.5130721926689148


def make_system(route: str, score: float | None, reranker: object | None = object()) -> RecipeRAGSystem:
    system = RecipeRAGSystem.__new__(RecipeRAGSystem)
    system.config = RAGConfig(_env_file=None, refuse_threshold=THRESHOLD)
    system.data_module = MagicMock()
    system.data_module.get_parent_documents.return_value = [
        Document(page_content="宫保鸡丁的做法", metadata={"dish_name": "宫保鸡丁"})
    ]
    metadata = {} if score is None else {"rerank_score": score, "dish_name": "宫保鸡丁"}
    system.retrieval_module = MagicMock()
    system.retrieval_module.reranker = reranker
    system.retrieval_module.search_with_ranking.return_value = ([Document(page_content="...", metadata=metadata)], [])
    system.generation_module = MagicMock()
    system.generation_module.analyze_query.return_value = {
        "standalone_query": "酸菜鱼怎么做",
        "route": route,
        "search_query": "酸菜鱼怎么做",
        "filters": {},
        "degraded": False,
    }
    system.generation_module.generate_answer.return_value = "正常回答"
    return system


class TestRefusal(unittest.TestCase):
    def test_low_score_refuses_without_generation(self):
        system = make_system("detail", 0.2)
        answer, sources, analysis = system.ask_question("酸菜鱼怎么做", return_sources=True)

        self.assertEqual(answer, REFUSE_ANSWER)
        self.assertEqual(sources, [])
        self.assertTrue(analysis["refused"])
        self.assertEqual(analysis["top_score"], 0.2)
        system.generation_module.generate_answer.assert_not_called()

    def test_score_at_or_above_threshold_generates(self):
        system = make_system("detail", THRESHOLD)
        answer, _sources, analysis = system.ask_question("宫保鸡丁怎么做", return_sources=True)

        self.assertEqual(answer, "正常回答")
        self.assertFalse(analysis["refused"])
        system.generation_module.generate_answer.assert_called_once()

    def test_missing_reranker_does_not_refuse(self):
        system = make_system("detail", 0.01, reranker=None)
        answer, _sources, analysis = system.ask_question("酸菜鱼怎么做", return_sources=True)

        self.assertEqual(answer, "正常回答")
        self.assertFalse(analysis["refused"])
        system.generation_module.generate_answer.assert_called_once()

    def test_list_route_does_not_refuse(self):
        system = make_system("list", 0.2)
        answer, _sources, analysis = system.ask_question("推荐几个简单的素菜", return_sources=True)

        self.assertEqual(answer, "正常回答")
        self.assertFalse(analysis["refused"])
        system.generation_module.generate_answer.assert_called_once()

    def test_disabled_threshold_does_not_refuse(self):
        system = make_system("detail", 0.01)
        system.config = RAGConfig(_env_file=None, refuse_threshold=None)
        answer, _sources, analysis = system.ask_question("酸菜鱼怎么做", return_sources=True)

        self.assertEqual(answer, "正常回答")
        self.assertFalse(analysis["refused"])
        system.generation_module.generate_answer.assert_called_once()


if __name__ == "__main__":
    unittest.main()
