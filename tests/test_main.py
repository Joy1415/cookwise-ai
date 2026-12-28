import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document

from config import RAGConfig
from main import RecipeRAGSystem


def make_system(route: str) -> RecipeRAGSystem:
    """跳过 __init__ 的数据路径和 Key 检查，各模块都用假对象"""
    system = RecipeRAGSystem.__new__(RecipeRAGSystem)
    system.config = RAGConfig(_env_file=None)
    system.data_module = MagicMock()
    system.data_module.get_parent_documents.return_value = [Document(page_content="...", metadata={"dish_name": "A"})]
    system.retrieval_module = MagicMock()
    system.retrieval_module.reranker = None
    system.retrieval_module.search_with_ranking.return_value = ([Document(page_content="...")], [])
    system.generation_module = MagicMock()
    system.generation_module.analyze_query.return_value = {
        "standalone_query": "推荐一道素菜",
        "route": route,
        "search_query": "推荐一道素菜",
        "filters": {},
        "degraded": False,
    }
    system.generation_module.generate_answer.return_value = "正常回答"
    return system


class TestAnswerMode(unittest.TestCase):
    def test_list_route_asks_llm_with_candidates(self):
        system = make_system("list")
        system.ask_question("只选一道菜", stream=True)

        mode = system.generation_module.stream_answer.call_args.args[2]
        self.assertEqual(mode, "recommend")
        top_k = system.retrieval_module.search_with_ranking.call_args.args[2]
        self.assertEqual(top_k, system.config.list_top_k)

    def test_detail_route_uses_step_by_step(self):
        system = make_system("detail")
        system.ask_question("A怎么做")
        self.assertEqual(system.generation_module.generate_answer.call_args.args[2], "step_by_step")

    def test_sources_follow_context_budget(self):
        system = make_system("detail")
        system.config = RAGConfig(_env_file=None, max_context_length=80)
        system.data_module.get_parent_documents.return_value = [
            Document(page_content="甲" * 40, metadata={"dish_name": "甲菜", "category": "素菜", "difficulty": "简单"}),
            Document(page_content="乙" * 40, metadata={"dish_name": "乙菜", "category": "素菜", "difficulty": "简单"}),
        ]
        system.generation_module.generate_answer.return_value = "甲菜的做法【甲菜】"

        _answer, sources, analysis = system.ask_question("怎么做", return_sources=True)

        self.assertEqual([source["dish_name"] for source in sources], ["甲菜"])
        self.assertIn("甲菜", analysis["context"])
        self.assertNotIn("乙菜", analysis["context"])
        self.assertEqual(analysis["citations"]["invalid"], [])
        self.assertIn("甲菜", system.generation_module.generate_answer.call_args.args[1])


if __name__ == "__main__":
    unittest.main()
