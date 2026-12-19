import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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


if __name__ == "__main__":
    unittest.main()
