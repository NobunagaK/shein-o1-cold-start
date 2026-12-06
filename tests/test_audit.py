import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.audit import audit


class AuditTest(unittest.TestCase):
    def test_missing_inputs_are_counted_and_overlapping_ids_fail(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            item = {"listing_batch": "B01", "shop_id": "s", "cate_code": "c",
                    "price": None, "attr_vals": None, "item_id": "i1"}
            pd.DataFrame([dict(item, tier="A")]).to_csv(root / "train.csv", index=False)
            path = root / "test_public.csv"
            pd.DataFrame([dict(item, item_id="i2", listing_batch="B06")]).to_csv(path, index=False)
            for file, key in (("shop_hist_monthly", "shop_id"), ("category_trend", "cate_code")):
                pd.DataFrame([{key: item[key], "batch": "B01"}]).to_csv(root / (file + ".csv"), index=False)
            result = json.loads(audit(root, root / "audit.json").read_text())
            self.assertEqual(result["batches"]["B06"]["missing_price"], 1)
            self.assertEqual(result["items_without_matching_snapshot"]["category_trend.csv"], 1)
            pd.DataFrame([item]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "overlapping"):
                audit(root, root / "audit.json")
