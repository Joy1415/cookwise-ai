import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document

from rag_modules.data_preparation import DataPreparationModule
from rag_modules.index_construction import MANIFEST_FILE, IndexConstructionModule

RECIPE = """# 凉拌黄瓜的做法

预估烹饪难度：★★

## 必备原料和工具

* 黄瓜

## 操作

* 拍碎黄瓜
"""


def make_index_module(model_name: str, save_path: str = "unused") -> IndexConstructionModule:
    """跳过 setup_embeddings，不加载嵌入模型"""
    module = IndexConstructionModule.__new__(IndexConstructionModule)
    module.model_name = model_name
    module.index_save_path = save_path
    module.embeddings = object()
    module.vectorstore = None
    return module


class TestFingerprint(unittest.TestCase):
    def setUp(self):
        self.chunks = [Document(page_content="黄瓜", metadata={"chunk_id": "p_0"})]

    def test_same_input_same_fingerprint(self):
        module = make_index_module("m1")
        self.assertEqual(module.compute_fingerprint(self.chunks), module.compute_fingerprint(list(self.chunks)))

    def test_content_or_model_change_invalidates(self):
        base = make_index_module("m1").compute_fingerprint(self.chunks)
        edited = [Document(page_content="黄瓜 改", metadata={"chunk_id": "p_0"})]
        self.assertNotEqual(base, make_index_module("m1").compute_fingerprint(edited))
        self.assertNotEqual(base, make_index_module("m2").compute_fingerprint(self.chunks))

    def test_load_index_rejects_stale_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, MANIFEST_FILE).write_text(
                json.dumps({"embedding_model": "m1", "fingerprint": "old"}), encoding="utf-8"
            )
            self.assertIsNone(make_index_module("m1", tmp).load_index("new"))
            self.assertIsNone(make_index_module("m2", tmp).load_index("old"))

    def test_load_index_without_manifest_rebuilds(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(make_index_module("m1", tmp).load_index("any"))

    def test_load_index_rejects_corrupt_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, MANIFEST_FILE).write_text("{", encoding="utf-8")
            self.assertIsNone(make_index_module("m1", tmp).load_index("any"))

    def test_load_index_rejects_vector_count_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, MANIFEST_FILE).write_text(
                json.dumps({"embedding_model": "m1", "fingerprint": "fp", "num_vectors": 2}),
                encoding="utf-8",
            )
            loaded = MagicMock()
            loaded.index.ntotal = 1
            with patch("rag_modules.index_construction.FAISS.load_local", return_value=loaded):
                self.assertIsNone(make_index_module("m1", tmp).load_index("fp"))


class TestDataPreparation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        for rel in ["dishes/vegetable_dish/凉拌黄瓜/凉拌黄瓜.md", "dishes/template/示例菜/示例菜.md"]:
            path = root / rel
            path.parent.mkdir(parents=True)
            path.write_text(RECIPE, encoding="utf-8")
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def test_loads_metadata_and_skips_template(self):
        module = DataPreparationModule(str(self.root))
        docs = module.load_documents()
        self.assertEqual([d.metadata["dish_name"] for d in docs], ["凉拌黄瓜"])
        self.assertEqual(docs[0].metadata["category"], "素菜")
        self.assertEqual(docs[0].metadata["difficulty"], "简单")

    def test_chunk_ids_are_deterministic(self):
        def chunk_ids():
            module = DataPreparationModule(str(self.root))
            module.load_documents()
            return [c.metadata["chunk_id"] for c in module.chunk_documents()]

        first = chunk_ids()
        self.assertGreater(len(first), 1)
        self.assertEqual(first, chunk_ids())

    def test_parent_documents_deduplicated(self):
        module = DataPreparationModule(str(self.root))
        module.load_documents()
        chunks = module.chunk_documents()
        parents = module.get_parent_documents(chunks)
        self.assertEqual(len(parents), 1)

    def test_category_labels_have_stable_order(self):
        labels = DataPreparationModule.get_supported_categories()
        self.assertEqual(labels, list(dict.fromkeys(DataPreparationModule.CATEGORY_MAPPING.values())))
        self.assertIn("半成品", labels)


if __name__ == "__main__":
    unittest.main()
