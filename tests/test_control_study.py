"""Exercise forward folds, reproducible artifacts and the pre-B05 selection lock."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd


@unittest.skipUnless(importlib.util.find_spec("torch"), "research controls require PyTorch")
class ControlStudyTest(unittest.TestCase):
    def make_data(self, root):
        records, history, trend = [], [], []
        for i in range(1, 7):
            batch = f"B{i:02d}"
            for j in range(10):
                category = f"category_{i}" if j < 5 else "shared"
                records.append({"item_id": f"item_{i}_{j}", "shop_id": f"shop_{j % 2}",
                                "listing_batch": batch, "cate_code": category, "shop_main_cate": "main",
                                "fulfillment_mode": "mode", "attr_vals": "a；b", "price": j + 1,
                                "tier": ("D", "C", "B", "A", "S")[j % 5]})
            for shop in ("shop_0", "shop_1"):
                history.append({"shop_id": shop, "batch": batch, "cum_sku": i,
                                "hit_rate_band": "unknown", "gmv_band": 1})
            for cat in ("shared", f"category_{i}"):
                trend.append({"cate_code": cat, "batch": batch, "demand_index": 50, "supply_count": 30})
        frame = pd.DataFrame(records)
        frame[frame.listing_batch < "B06"].to_csv(root / "train.csv", index=False)
        frame[frame.listing_batch == "B06"].drop(columns="tier").to_csv(root / "test_public.csv", index=False)
        pd.DataFrame(history).to_csv(root / "shop_hist_monthly.csv", index=False)
        pd.DataFrame(trend).to_csv(root / "category_trend.csv", index=False)
        # A constant score intentionally forces the documented lower-capacity tie break.
        (root / "evaluate.py").write_text("print('客观总分 : +0.2500')\n", encoding="utf-8")
        (root / "cost_matrix.csv").write_text("true_tier,decision,cost\n", encoding="utf-8")

    def test_late_fold_selection_and_reload(self):
        from src import control_study as study
        from src.control_predict import predict_file

        with TemporaryDirectory() as tmp, patch.object(study, "TARGETS", (2000, 3000, 4000, 5000, 6000)), \
                patch.dict(study.SETTINGS, {"epochs": 1, "batch_size": 16}):
            root = Path(tmp)
            self.make_data(root)
            out = root / "result"
            def run(stage, *tiers):
                return study.run_study("mlp", root, out, tiers or (1, 2, 3, 4, 5), stage)

            family = run("development", 1)
            fold = family / "tier_1" / "B03"
            feature_schema = json.loads((fold / "feature_schema.json").read_text())
            self.assertEqual(set(feature_schema["history_priors"]["by_batch"]), {"B01", "B02"})
            neural_schema = json.loads((fold / "neural_schema.json").read_text())
            self.assertNotIn("category_3", neural_schema["levels"][neural_schema["categorical"].index("cate_code")])
            receipt = (fold / "receipt.json").read_bytes()
            run("development", 1)
            self.assertEqual((fold / "receipt.json").read_bytes(), receipt)
            with self.assertRaisesRegex(ValueError, "Missing or stale"):
                run("selection")
            self.assertFalse((family / "selection.json").exists())
            self.assertFalse((family / "tier_1" / "B05").exists())
            run("development", 2, 3, 4, 5)
            # A file with the right name but modified weights cannot enter selection.
            weights = fold / "weights.pt"
            original = weights.read_bytes()
            weights.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Missing or stale"):
                run("selection")
            weights.write_bytes(original)
            run("selection")
            selection = json.loads((family / "selection.json").read_text())
            self.assertEqual(selection["selected_tier"], 1)
            self.assertEqual(len(selection["development_means"]), 5)
            self.assertEqual({p.parent.name for p in family.glob("tier_*/B05")}, {"tier_1"})

            run("full", 3)
            full = family / "tier_3" / "full"
            evidence = json.loads((full / "receipt.json").read_text())
            self.assertEqual(evidence["training_batches"], ["B01", "B02", "B03", "B04", "B05"])
            self.assertEqual((evidence["training_rows"], evidence["prediction_rows"]), (50, 10))
            self.assertIsNone(evidence["official_score"])
            replay = root / "replay.csv"
            predict_file(full, root, replay)
            self.assertEqual((full / "submission.csv").read_bytes(), replay.read_bytes())
