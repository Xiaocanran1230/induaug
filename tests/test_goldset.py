import tempfile
import unittest
from pathlib import Path

from induaug.evaluation import GoldSetManifest, GoldSetViolation


class GoldSetTest(unittest.TestCase):
    def test_manifest_detects_modification_and_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "a.bin"
            second = root / "b.bin"
            first.write_bytes(b"real-a")
            second.write_bytes(b"real-b")
            manifest = GoldSetManifest.create(root, [first, second])
            path = root / "manifest.json"
            manifest.save(path)
            loaded = GoldSetManifest.load(path, root)
            loaded.verify_files()
            with self.assertRaises(GoldSetViolation):
                loaded.assert_disjoint([first])
            copied_training_file = root / "copied-training.bin"
            copied_training_file.write_bytes(b"real-a")
            with self.assertRaises(GoldSetViolation):
                loaded.assert_disjoint([copied_training_file])
            second.write_bytes(b"changed")
            with self.assertRaises(GoldSetViolation):
                loaded.verify_files()


if __name__ == "__main__":
    unittest.main()
