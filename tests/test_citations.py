import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag_modules.citations import check_citations, validate_answer


class TestCitations(unittest.TestCase):
    def test_valid_citation(self):
        result = check_citations("先切丁【宫保鸡丁】", ["宫保鸡丁"])
        self.assertEqual(result["cited"], ["宫保鸡丁"])
        self.assertEqual(result["invalid"], [])
        self.assertTrue(result["has_citation"])

    def test_unknown_dish_is_invalid(self):
        result = check_citations("先切丁【宫保鸡丁】", ["鱼香肉丝"])
        self.assertEqual(result["invalid"], ["宫保鸡丁"])

    def test_duplicate_citation_kept_once(self):
        result = check_citations("切丁【宫保鸡丁】，再炒【宫保鸡丁】", ["宫保鸡丁"])
        self.assertEqual(result["cited"], ["宫保鸡丁"])

    def test_no_citation(self):
        result = check_citations("先把鸡肉切丁。", ["宫保鸡丁"])
        self.assertEqual(result["cited"], [])
        self.assertFalse(result["has_citation"])

    def test_empty_answer_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_answer("  ", [{"dish_name": "宫保鸡丁"}], refused=False)

    def test_refusal_skips_citation_check(self):
        self.assertIsNone(validate_answer("暂时无法回答。", [], refused=True))


if __name__ == "__main__":
    unittest.main()
