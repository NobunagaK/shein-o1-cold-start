import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from src.control_archive import ASSETS, package_models


class ControlArchiveTest(unittest.TestCase):
    def test_only_complete_full_data_checkpoints_are_published(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for family in ("mlp", "ft_transformer"):
                for tier in range(1, 6):
                    run = root / family / f"tier_{tier}" / "full"
                    run.mkdir(parents=True)
                    config = {"model": family, "tier": tier}
                    (run / "config.json").write_text(json.dumps(config))
                    for asset in ASSETS[1:]:
                        (run / asset).write_bytes(b"fixture")
                    (run / "submission.csv").write_text("item_id,score,decision\n")
                    receipt = {"signature": {"config": config}, "fold": "full",
                               "trainable_parameters": 10, "training_rows": 2,
                               "sha256": {n: hashlib.sha256((run/n).read_bytes()).hexdigest() for n in ASSETS}}
                    (run / "receipt.json").write_text(json.dumps(receipt))
            target = package_models(root, root / "controls.zip")
            original = target.read_bytes()
            with ZipFile(target) as archive:
                self.assertEqual(len(json.loads(archive.read("manifest.json"))["models"]), 10)
                self.assertFalse(any(name.endswith(".csv") for name in archive.namelist()))
                self.assertIn("src/models/tjepa.py", archive.namelist())
            (root / "ft_transformer/tier_5/full/weights.pt").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "checksum"):
                package_models(root, target)
            self.assertEqual(target.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
