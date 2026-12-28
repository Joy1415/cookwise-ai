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
    system.retrieval_module.search_with_ranking.return_value = ([Document(page_content="...")], [])
    system.generation_module = MagicMock()
    system.generation_module.analyze_query.return_value = {
        "standalone_query": "推荐一道素菜",
        "route": route,
        "search_query": "推荐一道素菜",
        "filters": {},
        "degraded": False,
    }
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


if __name__ == "__main__":
    unittest.main()
