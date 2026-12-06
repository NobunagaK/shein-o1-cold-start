import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src import capacity


class CapacityTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        (self.data / "train.csv").write_text("listing_batch\nB01\nB02\nB03\nB04\nB05\n")
        for name in ("shop_hist_monthly.csv", "category_trend.csv"):
            (self.data / name).write_text("fixture")
        self.calls = []
        self.fail_once = None
        self.interrupt_once = None
        self.env = {"python": "test"}
        self.addCleanup(patch.stopall)
        patch.object(capacity, "_environment", side_effect=lambda model: self.env).start()
        patch.object(capacity, "train_model", side_effect=self.training).start()

    def training(self, model, data_dir, output_dir, config_path, val_batch):
        self.assertEqual(model, "tjepa_resnet")
        self.assertIsNone(val_batch)
        cfg = json.loads(config_path.read_text())
        width = cfg["embedding_dim"]
        self.calls.append(width)
        self.assertTrue(cfg["history_priors"] and cfg["finetune_epochs"] > 0)
        if width == self.fail_once:
            self.fail_once = None
            raise ArithmeticError("fit failed")
        if width == self.interrupt_once:
            self.interrupt_once = None
            raise KeyboardInterrupt()
        run = output_dir / model / "full"
        (run / "model").mkdir(parents=True, exist_ok=True)
        for name in capacity.ASSETS:
            (run / name).write_text("asset", encoding="utf-8")
        metrics = dict(inference_parameters=width * 100, training_wall_seconds=1.5,
                       device="cpu", device_name="test CPU")
        if width == 48:
            metrics.update(device="cuda:0", device_name="test GPU", peak_allocated_vram_bytes=4096)
        (run / "training_metrics.json").write_text(json.dumps(metrics))
        (run / "config.json").write_text(json.dumps(cfg))
        return run / "model"

    def rows(self, folder):
        with (folder / "capacity" / "summary.csv").open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def test_subset_portability_full_resume_and_invalidations(self):
        source = self.root / "scratch"
        dest = self.root / "outputs"
        path = capacity.train_capacities(self.data, source, widths=[48, 16])
        self.assertEqual(self.calls, [16, 48])
        self.assertEqual(path, source / "capacity" / "summary.csv")
        (dest / "capacity").mkdir(parents=True)
        for width in self.calls:
            name = capacity.SIZES[width]
            shutil.copytree(source / "capacity" / name, dest / "capacity" / name)
        capacity.train_capacities(self.data, dest)
        self.assertEqual(self.calls, [16, 48, 32, 64, 96])
        rows = self.rows(dest)
        self.assertEqual([r["status"] for r in rows], ["ok"] * 5)
        self.assertEqual([int(r["embedding_dim"]) for r in rows], [16, 32, 48, 64, 96])
        self.assertEqual(rows[2]["device_name"], "test GPU")
        self.assertEqual(rows[2]["peak_allocated_vram_bytes"], "4096")
        self.assertEqual(rows[0]["peak_allocated_vram_bytes"], "")
        model = dest / "capacity" / rows[0]["model_dir"]
        self.assertTrue((model / "tjepa_resnet.npz").exists())
        capacity.train_capacities(self.data, dest)
        self.assertEqual(len(self.calls), 5)
        (model / "tjepa_resnet.npz").write_text("truncated")
        capacity.train_capacities(self.data, dest)
        self.assertEqual(self.calls[5:], [16])
        self.env["python"] = "changed"
        capacity.train_capacities(self.data, dest, [32])
        self.assertEqual(self.calls[6:], [32])
        (self.data / "shop_hist_monthly.csv").write_text("new history")
        capacity.train_capacities(self.data, dest, [32])
        self.assertEqual(self.calls[7:], [32])

    def test_failed_and_interrupted_fits_recover(self):
        dest = self.root / "outputs"
        self.fail_once = 32
        with self.assertRaisesRegex(RuntimeError, "failed fit"):
            capacity.train_capacities(self.data, dest)
        self.assertEqual([r["status"] for r in self.rows(dest)], ["ok", "failed", "ok", "ok", "ok"])
        capacity.train_capacities(self.data, dest)
        self.assertEqual(self.calls[5:], [32])
        self.env["python"] = "new"
        self.interrupt_once = 48
        with self.assertRaises(KeyboardInterrupt):
            capacity.train_capacities(self.data, dest)
        self.assertEqual([r["status"] for r in self.rows(dest)], ["ok", "ok", "interrupted", "pending", "pending"])
        capacity.train_capacities(self.data, dest)
        self.assertEqual(self.calls[-3:], [48, 64, 96])

    def test_full_training_data_and_supported_widths(self):
        with self.assertRaisesRegex(ValueError, "supported widths"):
            capacity.train_capacities(self.data, self.root, [512])
        (self.data / "train.csv").write_text("listing_batch\nB01\n")
        with self.assertRaisesRegex(ValueError, "B01 to B05"):
            capacity.train_capacities(self.data, self.root)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
