import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src import pretraining_study as study


class PretrainingStudyTest(unittest.TestCase):
    def test_published_recipe_matches_selection_record(self):
        published = study._read(study.CONFIG_DIR / "five_family_selection.json")
        winner = min(published["finalists"], key=lambda r: (-float(r["B05"]), -float(r["development_mean"]),
                                                            study.FAMILY_ORDER.index(r["family"])))
        self.assertEqual((winner["family"], winner["capacity"]),
                         (published["selected_family"], published["selected_capacity"]))
        recipe = study.paired_configs()[winner["family"]][winner["capacity"]]
        self.assertEqual(published["selected_config"], recipe)
        self.assertEqual(study._read(study.CONFIG_DIR / "five_family_selected.json"), recipe)

    def test_paired_configs_and_two_stage_ties(self):
        paired = study.paired_configs()
        for width, cfg in paired["tjepa_resnet"].items():
            self.assertEqual(cfg["pretrain_epochs"], 6)
            self.assertEqual(paired["no_pretrain"][width], dict(cfg, pretrain_epochs=0))
        rows = {family: [{"capacity": n, "B03": "0.2100", "B04": "0.1900", "B05": "0.2900"}
                         for n in capacities] for family, capacities in study.CAPACITIES.items()}
        # The best B05 at a nonselected width must not reach the final comparison.
        rows["mlp"][-1].update(B03="0.0000", B05="0.9999")
        selected = study.select_families(rows)
        self.assertEqual((selected["selected_family"], selected["selected_capacity"]), ("xgboost", 140))
        rows["no_pretrain"][1]["B04"] = "0.1910"
        selected = study.select_families(rows)
        self.assertEqual((selected["selected_family"], selected["selected_capacity"]), ("no_pretrain", 32))
        rows["tjepa_resnet"][0]["B05"] = "0.2901"
        self.assertEqual(study.select_families(rows)["selected_family"], "tjepa_resnet")

    def test_full_schedule_and_public_selection(self):
        refs = study._read(study.CONFIG_DIR / "pretraining_references.json")
        folds, fulls = [], []
        def fold(data, trial, batch, deadline, model):
            cfg = json.loads((trial / "config.json").read_text())
            if batch == "B05":
                locked = json.loads((trial.parents[1] / "development_selection.json").read_text())
                self.assertEqual(len(locked), 5)
                self.assertTrue(all("B05" not in row for row in locked))
            folds.append((cfg["pretrain_epochs"], cfg["embedding_dim"], batch))
            return "0.3100" if cfg["pretrain_epochs"] == 0 else "0.3000"
        def full(data, trial, items):
            fulls.append(trial.relative_to(root))
            return trial / study.MODEL / "full" / "model"
        with TemporaryDirectory() as tmp, patch.object(study, "_context", return_value={"inputs": refs["official_inputs_sha256"]}), \
                patch.object(study, "_run_fold", side_effect=fold), patch.object(study, "_full_model", side_effect=full):
            root = Path(tmp)
            (root / "test_public.csv").write_text("item_id\na\n")
            out = root / "comparison"
            selected = json.loads(study.run_study(root, out).read_text())
            self.assertEqual((selected["selected_family"], selected["selected_capacity"]), ("no_pretrain", 16))
            self.assertEqual(selected["selected_config"], study.paired_configs()["no_pretrain"][16])
            self.assertEqual(selected["selected_config"], json.loads((out / "selected_config.json").read_text()))
            self.assertEqual(len(selected["finalists"]), 5)
            self.assertEqual(len((out / "summary.csv").read_text().splitlines()), 26)
            self.assertEqual(len(set(folds)), 30)
            self.assertEqual(len(set(fulls)), 10)
