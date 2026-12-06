"""Check that exported XGBoost prefixes reproduce independently fitted models."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import xgboost as xgb

from src.models import xgboost_model


class TreeCapacityExportTest(unittest.TestCase):
    def test_full_ladder_and_safe_destinations(self):
        rng = np.random.default_rng(511)
        labels = rng.integers(5, size=110)
        categories = np.array(["饰品", "灯", "杯子", "画", "书"])
        items = pd.DataFrame({"price": labels + rng.normal(size=len(labels)),
                              "category": categories[(labels + rng.integers(2, size=len(labels))) % 5]})
        probe = pd.DataFrame({"price": [np.nan, 3.0, 0.1], "category": ["书", "未出现", None]})
        counts = (140, 200, 260, 320, 400)
        params = {"tree_method": "hist", "eta": 0.045, "max_depth": 3,
                  "subsample": 0.85, "colsample_bytree": 0.9, "seed": 2026}

        with TemporaryDirectory() as root:
            root = Path(root)
            source = root / "full"
            filename = xgboost_model.MODEL_FILE
            xgboost_model.fit(items, labels, {"params": params, "num_boost_round": counts[-1]}, source)
            original = (source / filename).read_bytes()
            targets = {n: root / str(n) for n in counts}
            stats = xgboost_model.save_prefixes(source, targets)
            for n in counts:
                with self.subTest(rounds=n):
                    fitted = root / "independent"
                    xgboost_model.fit(items, labels, {"params": params, "num_boost_round": n}, fitted)
                    expected = xgb.Booster(model_file=fitted / filename)
                    actual = xgb.Booster(model_file=targets[n] / filename)
                    self.assertEqual(actual.num_boosted_rounds(), n)
                    self.assertEqual(actual.attr("input_schema"), expected.attr("input_schema"))
                    self.assertEqual(actual.feature_types, expected.feature_types)
                    dumps = actual.get_dump(dump_format="json")
                    self.assertEqual(dumps, expected.get_dump(dump_format="json"))
                    np.testing.assert_array_equal(xgboost_model.predict_proba(probe, targets[n]),
                                                  xgboost_model.predict_proba(probe, fitted))
                    nodes = [json.loads(tree) for tree in dumps]
                    splits = leaves = 0
                    while nodes:
                        node = nodes.pop()
                        if "leaf" in node:
                            leaves += 1
                        else:
                            splits += 1
                            nodes.extend(node["children"])
                    self.assertEqual(stats[n], {"num_boost_round": n, "tree_count": 5 * n,
                                                "leaf_count": leaves, "split_count": splits})
            self.assertEqual((targets[400] / filename).read_bytes(), original)
            self.assertEqual((source / filename).read_bytes(), original)

            untouched = root / "untouched"
            with self.assertRaises(FileExistsError):
                xgboost_model.save_prefixes(source, {100: untouched, 140: targets[140]})
            with self.assertRaises(ValueError):
                xgboost_model.save_prefixes(source, {140: source})
            with self.assertRaises(ValueError):
                xgboost_model.save_prefixes(source, {401: untouched})
            with self.assertRaises(ValueError):
                xgboost_model.save_prefixes(source, {140: untouched, 200: untouched})
            self.assertFalse(untouched.exists())
            self.assertEqual((source / filename).read_bytes(), original)
