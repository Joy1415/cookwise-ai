import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document

from rag_modules.retrieval_optimization import RetrievalOptimizationModule, matches_filters, tokenize


def make_chunk(parent: str, index: int, content: str, **meta) -> Document:
    return Document(
        page_content=content,
        metadata={
            "chunk_id": f"{parent}_{index}",
            "parent_id": parent,
            "dish_name": parent,
            "chunk_index": index,
            **meta,
        },
    )


class FakeIndex:
    def __init__(self, ntotal):
        self.ntotal = ntotal


class FakeVectorStore:
    """按预设顺序返回文档，并像 LangChain FAISS 一样在 fetch_k 个候选里应用 filter"""

    def __init__(self, ordered_docs):
        self.ordered_docs = ordered_docs
        self.index = FakeIndex(len(ordered_docs))
        self.calls = []

    def similarity_search(self, query, k=4, filter=None, fetch_k=20):
        self.calls.append({"k": k, "filter": filter, "fetch_k": fetch_k})
        docs = self.ordered_docs[:fetch_k] if filter else self.ordered_docs
        if filter:
            docs = [d for d in docs if filter(d.metadata)]
        return docs[:k]


class FakeReranker:
    def __init__(self, preferred: str):
        self.preferred = preferred

    def rerank(self, query, docs):
        return [1.0 if d.metadata["dish_name"] == self.preferred else 0.0 for d in docs]


class TestHelpers(unittest.TestCase):
    def test_matches_filters_single_and_list_values(self):
        meta = {"category": "素菜", "difficulty": "简单"}
        self.assertTrue(matches_filters(meta, {}))
        self.assertTrue(matches_filters(meta, {"category": "素菜"}))
        self.assertTrue(matches_filters(meta, {"difficulty": ["简单", "中等"]}))
        self.assertFalse(matches_filters(meta, {"category": "荤菜"}))
        self.assertFalse(matches_filters(meta, {"missing": "x"}))

    def test_tokenize_drops_stopwords_and_punctuation(self):
        tokens = tokenize("包菜怎么做？")
        self.assertIn("包菜", tokens)
        self.assertNotIn("怎么", tokens)
        self.assertNotIn("做", tokens)
        self.assertNotIn("？", tokens)


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            make_chunk("手撕包菜", 0, "手撕包菜 包菜 五花肉", category="素菜", difficulty="中等"),
            make_chunk("手撕包菜", 1, "包菜 洗净 撕成小片", category="素菜", difficulty="中等"),
            make_chunk("红烧肉", 0, "红烧肉 五花肉 冰糖", category="荤菜", difficulty="中等"),
            make_chunk("凉拌黄瓜", 0, "黄瓜 拍碎 凉拌", category="素菜", difficulty="简单"),
        ]
        self.vectorstore = FakeVectorStore([self.chunks[2], self.chunks[0], self.chunks[1], self.chunks[3]])
        self.retrieval = RetrievalOptimizationModule(self.vectorstore, self.chunks, candidate_k=10)

    def test_rrf_prefers_docs_found_by_both_channels(self):
        a, b, c = self.chunks[0], self.chunks[2], self.chunks[3]
        ranked = self.retrieval._rrf_rerank([b, a], [a, c])
        self.assertEqual(ranked[0].metadata["chunk_id"], a.metadata["chunk_id"])
        self.assertAlmostEqual(ranked[0].metadata["rrf_score"], 1 / 62 + 1 / 61)
        self.assertEqual(ranked[0].metadata["vector_rank"], 2)
        self.assertEqual(ranked[0].metadata["bm25_rank"], 1)

    def test_rrf_does_not_mutate_shared_documents(self):
        self.retrieval._rrf_rerank([self.chunks[0]], [self.chunks[0]])
        self.assertNotIn("rrf_score", self.chunks[0].metadata)

    def test_filters_are_applied_before_ranking_in_both_channels(self):
        selected, ranking = self.retrieval.search_with_ranking("五花肉", {"category": "素菜"}, top_k=3)
        self.assertTrue(all(d.metadata["category"] == "素菜" for d in selected))
        self.assertTrue(all(row["dish"] != "红烧肉" for row in ranking))
        # 有过滤条件时向量检索扫描全量候选，等价于前过滤
        self.assertEqual(self.vectorstore.calls[-1]["fetch_k"], len(self.chunks))

    def test_bm25_search_skips_chunks_without_matching_terms(self):
        docs = self.retrieval.bm25_search("黄瓜")
        self.assertEqual([d.metadata["dish_name"] for d in docs], ["凉拌黄瓜"])

    def test_diverse_keeps_one_chunk_per_recipe(self):
        selected, ranking = self.retrieval.search_with_ranking("包菜", {}, top_k=3, diverse=True)
        parents = [d.metadata["parent_id"] for d in selected]
        self.assertEqual(len(parents), len(set(parents)))
        self.assertIn("同一食谱已入选", [row["outcome"] for row in ranking])

    def test_reranker_reorders_candidates(self):
        self.retrieval.reranker = FakeReranker(preferred="凉拌黄瓜")
        selected, ranking = self.retrieval.search_with_ranking("包菜 黄瓜", {}, top_k=1)
        self.assertEqual(selected[0].metadata["dish_name"], "凉拌黄瓜")
        self.assertEqual(ranking[0]["rerank_score"], 1.0)

        selected, _ = self.retrieval.search_with_ranking("包菜 黄瓜", {}, top_k=1, use_rerank=False)
        self.assertNotIn("rerank_score", selected[0].metadata)


if __name__ == "__main__":
    unittest.main()
