import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.combo_entry import combine
from src.combo_package import package_combo
from src.package import PROJECT_ROOT


class CombinedSubmissionTest(unittest.TestCase):
    def test_align_by_id_without_changing_score_strings(self):
        ranks = pd.DataFrame({"item_id": ["B", "A"], "score": ["0.22011238481323267", "0.1"]})
        labels = pd.DataFrame({"item_id": ["A", "B"], "decision": ["放行", "驳回"]})
        combined = combine(ranks, labels)
        self.assertEqual(list(combined["score"]), list(ranks["score"]))
        self.assertEqual(list(combined["decision"]), ["驳回", "放行"])
        for bad_ids in [["B", "B"], ["X", "B"], [None, "B"], ["A"]]:
            bad = pd.DataFrame({"item_id": bad_ids, "decision": ["放行"] * len(bad_ids)})
            with self.assertRaises(ValueError):
                combine(ranks, bad)

    def test_refuse_zero_pretrained_decision_model_before_creating_archive(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            scores, decisions = root / "rank", root / "dec"
            scores.mkdir()
            decisions.mkdir()
            (scores / "manifest.json").write_text('{"model":"ordinal_lightgbm", "num_boost_round":320}')
            (decisions / "manifest.json").write_text('{"model":"tjepa_resnet"}')
            cfg = json.loads((PROJECT_ROOT / "configs/tjepa_selected.json").read_text())
            cfg["pretrain_epochs"] = 0
            np.savez(decisions / "tjepa_resnet.npz", metadata=json.dumps({"config": cfg}))
            with self.assertRaisesRegex(ValueError, "six-epoch"):
                package_combo(scores, decisions, root / "team.zip")
            self.assertFalse((root / "team.zip").exists())
