"""Verify the fixed retrospective schedule without training competition models."""

import csv
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import b05_review as review


class B05ReviewTest(unittest.TestCase):
    def test_existing_output_is_preserved(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame({"listing_batch": ["B01", "B02", "B03", "B04", "B05"],
                          "item_id": list(range(5))}).to_csv(root / "train.csv", index=False)
            existing = root / "existing"
            existing.mkdir()
            marker = existing / "selection.json"
            marker.write_text("original")
            with self.assertRaises(FileExistsError):
                review.review_b05(root, existing)
            self.assertEqual(marker.read_text(), "original")

    @unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("xgboost", "torch")),
                         "the four-family review requires the training dependencies")
    def test_twenty_fixed_configs_and_chronological_scoring(self):
        from src import control_study

        items = pd.DataFrame({"listing_batch": ["B01", "B02", "B03", "B04", "B05"],
                              "item_id": list(range(5)), "tier": list("DCBAS")})
        widths, tiers, prefixes = [], [], []

        def report(folder):
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "official_report.txt").write_text("客观总分 : +0.2500\n", encoding="utf-8")

        def native(model, data, out, requested, val_batch):
            self.assertEqual(val_batch, "B05")
            cfg = json.loads(requested.read_text())
            fold = out / model / val_batch
            report(fold)
            asset = fold / "model"
            asset.mkdir()
            if model == "xgboost":
                self.assertEqual(cfg, dict(review._read(review.CONFIG_DIR / "xgboost_selected.json"),
                                           num_boost_round=400))
                (asset / "features.json").write_text("{}")
            else:
                self.assertTrue(cfg["history_priors"])
                self.assertEqual(cfg["finetune_epochs"], 3)
                widths.append(cfg["embedding_dim"])
            return asset

        def control(out, data, rows, module, config, context, fold):
            self.assertEqual(fold, "B05")
            self.assertEqual(config["training"]["seed"], 2026)
            tiers.append((config["model"], config["tier"], config["spec"]))
            report(out / f"tier_{config['tier']}" / fold)

        def score(data, predictions, train, test, truth, out):
            self.assertEqual(train.item_id.tolist(), [0, 1, 2, 3])
            self.assertEqual(test.item_id.tolist(), [4])
            self.assertNotIn("tier", test)
            self.assertEqual(truth.tier.tolist(), ["S"])
            self.assertEqual(pd.read_csv(predictions).item_id.tolist(), [4])
            report(out)

        def predict(matrix, iteration_range):
            prefixes.append(iteration_range)
            return np.full((1, 5), 0.2)

        with TemporaryDirectory() as tmp, patch.object(review, "train_model", side_effect=native), \
                patch.object(control_study, "_source_context", return_value={}), \
                patch.object(control_study, "_run_fold", side_effect=control), \
                patch.object(review, "evaluate", side_effect=score), \
                patch.object(review, "transform"), patch("src.models.xgboost_model._matrix"), \
                patch("xgboost.Booster") as booster:
            model = booster.return_value
            model.num_boosted_rounds.return_value = 400
            model.attr.return_value = "{}"
            model.predict.side_effect = predict
            root = Path(tmp)
            items.to_csv(root / "train.csv", index=False)
            output = root / "retrospective"
            summary = review.review_b05(root, output)
            with summary.open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 20)
            self.assertEqual(len({r["official_report"] for r in rows}), 20)
            self.assertTrue(all((output / r["official_report"]).is_file() for r in rows))
            self.assertEqual({r["b05_objective"] for r in rows}, {"0.2500"})
            self.assertEqual(prefixes, [(0, n) for n in (140, 200, 260, 320)])
            self.assertEqual(widths, [16, 32, 48, 64, 96])
            self.assertEqual([(m, t) for m, t, _ in tiers],
                             [(m, t) for m in ("mlp", "ft_transformer") for t in range(1, 6)])
            self.assertEqual([spec["hidden_width"] for m, _, spec in tiers if m == "mlp"],
                             [144, 324, 503, 942, 1189])
            self.assertEqual([(spec["width"], spec["ffn_hidden"]) for m, _, spec in tiers if m == "ft_transformer"],
                             [(40, 72), (80, 136), (120, 208), (216, 416), (272, 520)])
            self.assertFalse(list(output.rglob("selection.json")))
