import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pydantic import ValidationError

from config import BASE_DIR, DEFAULT_CONFIG, RAGConfig


class TestConfig(unittest.TestCase):
    def test_base_dir_points_to_project_root(self):
        self.assertEqual(BASE_DIR, PROJECT_ROOT)

    def test_default_paths_are_under_project_root(self):
        self.assertEqual(Path(DEFAULT_CONFIG.data_path), PROJECT_ROOT / "data" / "cook")
        self.assertEqual(Path(DEFAULT_CONFIG.index_save_path), PROJECT_ROOT / "vector_index")

    def test_round_trip_dict_conversion(self):
        cfg_dict = DEFAULT_CONFIG.to_dict()
        restored = RAGConfig.from_dict(cfg_dict)
        self.assertEqual(restored, DEFAULT_CONFIG)

    def test_env_var_overrides_default(self):
        with patch.dict(os.environ, {"COOKWISE_TOP_K": "7"}):
            config = RAGConfig()
        self.assertEqual(config.top_k, 7)
        self.assertIsInstance(config.top_k, int)

    def test_api_key_is_secret(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-test"}):
            config = RAGConfig()
        self.assertNotIn("sk-test", repr(config))
        self.assertIsNotNone(config.deepseek_api_key)
        self.assertEqual(config.deepseek_api_key.get_secret_value(), "sk-test")

    def test_null_env_disables_refusal_threshold(self):
        with patch.dict(os.environ, {"COOKWISE_REFUSE_THRESHOLD": "null"}):
            config = RAGConfig(_env_file=None)
        self.assertIsNone(config.refuse_threshold)

    def test_non_positive_top_k_is_rejected(self):
        with self.assertRaises(ValidationError):
            RAGConfig(_env_file=None, top_k=0)

    def test_to_dict_excludes_api_key(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-test"}):
            config = RAGConfig()
        self.assertNotIn("deepseek_api_key", config.to_dict())


if __name__ == "__main__":
    unittest.main()
