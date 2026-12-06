import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data import load_split
from src.features import fit_schema, transform


class BatchFeaturesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rows = pd.DataFrame({
            "item_id": [f"item-{i}" for i in range(29)],
            "listing_batch": ["B01"] * 25 + ["B02", "B02", "B03", "B04"],
            "tier": ["C"] * 29,
            "shop_id": ["store"] * 29,
            "cate_code": ["leaf"] * 29,
            "attr_vals": ["old；old"] * 25 + ["future", "old；future", "future", "future"],
        })
        rows.to_csv(self.root / "train.csv", index=False)
        pd.DataFrame({
            "shop_id": ["store"] * 3, "batch": ["B01", "B02", "B04"],
            "cum_sku": [1, 3, 99], "hit_rate_band": ["a", "b", "z"], "gmv_band": [0, 2, 9],
        }).to_csv(self.root / "shop_hist_monthly.csv", index=False)
        pd.DataFrame({
            "cate_code": ["leaf"] * 3, "batch": ["B01", "B02", "B04"],
            "demand_index": [0.1, 0.4, 1.0], "supply_count": [5, 10, 90],
        }).to_csv(self.root / "category_trend.csv", index=False)

    def test_forward_split_and_train_only_terms(self):
        training, valid = load_split(self.root, "B02")
        self.assertEqual(set(training.listing_batch), {"B01"})
        self.assertEqual(valid.item_id.tolist(), ["item-25", "item-26"])
        self.assertNotIn("tier", valid)
        schema = json.loads(json.dumps(fit_schema(training)))
        self.assertEqual(schema["terms"], ["old"])
        reordered = valid.iloc[::-1]
        x = transform(reordered, self.root, schema)
        self.assertEqual(x.index.tolist(), reordered.index.tolist())
        self.assertEqual(x["tok_0"].tolist(), [1, 0])
        self.assertEqual(x.cum_sku.tolist(), [3, 3])
        self.assertEqual(x.supply_count.tolist(), [10, 10])
        self.assertEqual(x.demand_index.tolist(), [0.4, 0.4])
        self.assertTrue({"tier", "shop_id", "item_id", "listing_batch"}.isdisjoint(x.columns))

    def test_missing_snapshot_never_uses_a_future_batch(self):
        train, valid = load_split(self.root, "B03")
        x = transform(valid, self.root, fit_schema(train))
        self.assertTrue(x[["cum_sku", "demand_index", "supply_count"]].isna().all().all())

    def test_prediction_data_precedence(self):
        pd.DataFrame({"item_id": ["public"]}).to_csv(self.root / "test_public.csv", index=False)
        train, test = load_split(self.root)
        self.assertEqual(len(train), 29)
        self.assertEqual(test.item_id.tolist(), ["public"])
        pd.DataFrame({"item_id": ["runner"]}).to_csv(self.root / "test.csv", index=False)
        _, test = load_split(self.root)
        self.assertEqual(test.item_id.tolist(), ["runner"])


if __name__ == "__main__":
    unittest.main()
