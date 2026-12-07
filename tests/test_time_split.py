import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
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

    def test_configurable_term_frequency_and_size(self):
        train, _ = load_split(self.root, "B02")
        train["attr_vals"] = ["one"] * 14 + ["two"] * 8 + ["rare"] * 3
        self.assertEqual(fit_schema(train, min_df=4, max_terms=2)["terms"], ["one", "two"])
        self.assertEqual(fit_schema(train, min_df=1, max_terms=1)["terms"], ["one"])
        for bad in (0, -1, True, 0.25):
            with self.assertRaises(ValueError):
                fit_schema(train, min_df=bad)
            with self.assertRaises(ValueError):
                fit_schema(train, max_terms=bad)

    def test_listing_context_uses_only_training_prices(self):
        train, valid = load_split(self.root, "B02")
        train = train.iloc[:13].copy()
        train["cate_code"] = ["leaf"] * 5 + ["sparse"] * 2 + ["other"] * 6
        train["price"] = [10] * 5 + [20] * 2 + [100] * 6
        schema = json.loads(json.dumps(fit_schema(train, profile="listing_context"), allow_nan=False))
        self.assertEqual(schema["category_price_medians"], {"leaf": 10.0, "other": 100.0})
        self.assertEqual(schema["global_price_median"], 20.0)
        valid = valid.iloc[[0, 1, 1, 0]].copy().reset_index(drop=True)
        valid["cate_code"] = ["leaf", "sparse", "unseen", "leaf"]
        valid["price"] = [40.0, 40.0, 40.0, np.nan]
        valid["attr_vals"] = ["a； a ；b", "； ", "", "c"]
        x = transform(valid, self.root, schema)
        np.testing.assert_allclose(x.log_price_vs_category, [np.log(4), np.log(2), np.log(2), np.nan])
        np.testing.assert_allclose(x.log_price, [np.log1p(40)] * 3 + [np.nan])
        np.testing.assert_allclose(x.attr_value_count, [2, np.nan, np.nan, 1])
        np.testing.assert_allclose(x.log_cum_sku, [np.log1p(3)] * 4)
        np.testing.assert_allclose(x.log_supply_count, [np.log1p(10), np.nan, np.nan, np.log1p(10)])
        self.assertEqual(x.has_price_ref.tolist(), [1, 1, 1, 0])

    def test_empty_reference_and_legacy_schema(self):
        train, valid = load_split(self.root, "B02")
        train["price"] = np.nan
        valid["price"] = [8.5, np.nan]
        train["n_attr_types"] = -1
        valid["n_attr_types"] = [-1, 3]
        schema = json.loads(json.dumps(fit_schema(train, profile="listing_context"), allow_nan=False))
        self.assertIsNone(schema["global_price_median"])
        x = transform(valid, self.root, schema)
        self.assertTrue(x.log_price_vs_category.isna().all())
        np.testing.assert_allclose(x.n_attr_types, [np.nan, 3])
        base = fit_schema(train)
        legacy = {key: base[key] for key in ("item_features", "terms")}
        old_x = transform(valid, self.root, legacy)
        pd.testing.assert_frame_equal(old_x, transform(valid, self.root, base))
        self.assertNotIn("log_price", old_x)
        self.assertEqual(old_x.n_attr_types.tolist(), [-1, 3])

    def test_historical_priors_cannot_see_current_or_future_tiers(self):
        rows = pd.read_csv(self.root / "train.csv")
        rows["fulfillment_mode"] = "mode"
        rows["shop_main_cate"] = "main"
        changed = rows.copy()
        changed.loc[changed.listing_batch >= "B02", "tier"] = "S"
        shuffled = rows.sample(frac=1, random_state=42)
        schema = json.loads(json.dumps(fit_schema(shuffled, history_priors=True), allow_nan=False))
        self.assertEqual(schema["history_priors"]["through_batch"], "B04")
        self.assertNotIn("item-", json.dumps(schema["history_priors"]))
        x = transform(shuffled.drop(columns="tier"), self.root, schema).filter(like="prior_")
        modified = transform(shuffled, self.root, fit_schema(changed, history_priors=True)).filter(like="prior_")
        pd.testing.assert_frame_equal(x[shuffled.listing_batch <= "B02"], modified[shuffled.listing_batch <= "B02"])
        b01 = x[shuffled.listing_batch == "B01"]
        np.testing.assert_allclose(b01.filter(like="prior_p_"), 0.2)
        self.assertTrue((x.loc[shuffled.listing_batch == "B02", "prior_p_C"] > 0.2).all())
        self.assertTrue((modified.loc[shuffled.listing_batch == "B03", "prior_p_S"]
                         > x.loc[shuffled.listing_batch == "B03", "prior_p_S"]).all())

    def test_new_shops_inherit_leaf_category_history(self):
        train, valid = load_split(self.root, "B02")
        train["fulfillment_mode"] = valid["fulfillment_mode"] = "mode"
        train["shop_main_cate"] = valid["shop_main_cate"] = "main"
        train.loc[train.index[:5], "cate_code"] = "other_leaf"
        train.loc[train.index[:5], "tier"] = "S"
        valid["shop_id"] = ["new1", "new2"]
        valid["cate_code"] = ["leaf", "other_leaf"]
        schema = fit_schema(train, profile="listing_context", history_priors=True)
        x = transform(valid, self.root, schema)
        for metric in ("gain", "cost_difference"):
            np.testing.assert_allclose(x["prior_shop_id_" + metric], x["prior_cate_code_" + metric])
        self.assertGreater(x.prior_p_S.iloc[1], x.prior_p_S.iloc[0])
        np.testing.assert_allclose(x.filter(like="prior_p_").sum(axis=1), 1.0, atol=5e-7)
        self.assertNotIn("tier", x)
        self.assertNotIn("shop_id", x)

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
