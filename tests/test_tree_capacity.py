import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from src import tree_capacity


class TreeCapacityTest(unittest.TestCase):
    def test_one_fit_five_independent_assets_and_rollback(self):
        def fit(name, data_dir, out, config_path, val_batch):
            conf = json.loads(config_path.read_text())
            self.assertIsNone(val_batch)
            self.assertEqual(conf["num_boost_round"], 400)
            self.assertEqual(conf["params"]["max_depth"], 6)
            model = out / name / "full" / "model"
            model.mkdir(parents=True)
            for asset in ("features.json", "manifest.json"):
                (model / asset).write_text("{}")
            return model

        def export(source, models):
            stats = {}
            for n, model in models.items():
                model.mkdir(parents=True)
                (model / "xgboost.ubj").write_bytes(str(n).encode())
                stats[n] = {"num_boost_round": n, "tree_count": 5 * n,
                            "leaf_count": 10 * n, "split_count": 5 * n}
            return stats

        backend = ModuleType("src.models.xgboost_model")
        backend.save_prefixes = Mock(side_effect=export)
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {backend.__name__: backend}), \
                patch("src.train.train_model", side_effect=fit) as fit_mock:
            root = Path(tmp)
            (root / "train.csv").write_text("listing_batch\nB01\nB02\nB03\nB04\nB05\n")
            for name in ("shop_hist_monthly.csv", "category_trend.csv"):
                (root / name).write_text(name)
            cfg = root / "config.json"
            cfg.write_text(json.dumps({"num_boost_round": 2, "params": {"max_depth": 6}}))
            summary = tree_capacity.train_tree_capacities(root, root / "out", cfg)
            fit_mock.assert_called_once()
            backend.save_prefixes.assert_called_once()
            with summary.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([int(r["rounds"]) for r in rows], list(tree_capacity.ROUNDS))
            for row in rows:
                n = int(row["rounds"])
                model = summary.parent / row["model_dir"]
                self.assertEqual(int(row["trees"]), n * 5)
                self.assertEqual(row["status"], "ok")
                self.assertEqual((model / "xgboost.ubj").read_bytes(), str(n).encode())
                self.assertTrue(all((model.parent / asset).is_file() for asset in tree_capacity.ASSETS))
                config = json.loads((model.parent / "config.json").read_text())
                metrics = json.loads((model.parent / "training_metrics.json").read_text())
                self.assertEqual(config["num_boost_round"], n)
                self.assertEqual(config["params"]["max_depth"], 6)
                self.assertEqual(metrics["shared_fit_rounds"], 400)
                self.assertEqual(metrics["training_rows"], 5)

            # Changing only the chosen prediction prefix leaves the shared 400-round
            # fit intact. Changing an input requires fitting again.
            cfg.write_text(json.dumps({"num_boost_round": 260, "params": {"max_depth": 6}}))
            tree_capacity.train_tree_capacities(root, root / "out", cfg)
            fit_mock.assert_called_once()
            (root / "category_trend.csv").write_text("updated")
            before = {p: p.read_bytes() for p in summary.parent.rglob("*") if p.is_file()}
            backend.save_prefixes.side_effect = RuntimeError("interrupted prefix export")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                tree_capacity.train_tree_capacities(root, root / "out", cfg)
            self.assertTrue(all(p.read_bytes() == payload for p, payload in before.items()))


if __name__ == "__main__":
    unittest.main()
