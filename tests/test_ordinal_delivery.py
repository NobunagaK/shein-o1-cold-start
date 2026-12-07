"""Check the ordinal package whitelist and the locked six-family selection."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from src.ordinal_release import compare_six
from src.package import package_model, package_source
from src.train import CONFIG_DIR


class OrdinalDeliveryTest(unittest.TestCase):
    def test_frozen_selection_and_ordinal_package(self):
        selected = json.loads((CONFIG_DIR / "ordinal_component_selection.json").read_text())
        config = json.loads((CONFIG_DIR / "final_selected.json").read_text())
        self.assertEqual(len(selected["finalists"]), 6)
        self.assertEqual((selected["selected_family"], selected["selected_capacity"]), ("ordinal_lightgbm", 320))
        self.assertTrue(selected["B05_used_to_select_final_capacity"])
        self.assertEqual(selected["development_selected_rounds"], 400)
        self.assertEqual(selected["selected_metrics"]["B05"], "0.3285")
        self.assertEqual(config, selected["selected_config"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            names = {"manifest.json", "features.json", *(f"threshold_{i}.txt" for i in range(1, 5))}
            for name in names:
                (model / name).write_text('{"model":"ordinal_lightgbm"}')
            (model / "train.csv").write_text("excluded")
            zip_path = package_model(model, root / "team.zip")
            original = zip_path.read_bytes()
            with ZipFile(zip_path) as archive:
                self.assertEqual(set(archive.namelist()),
                                 {"predict.py", "RUN.md", "src/__init__.py", "src/models/__init__.py",
                                  "src/models/ordinal_model.py", *(f"model/{n}" for n in names)})
            (model / "threshold_1.txt").unlink()
            with self.assertRaises(FileNotFoundError):
                package_model(model, zip_path)
            self.assertEqual(original, zip_path.read_bytes())
            with ZipFile(package_source(root / "source.zip")) as archive:
                required = {"src/ordinal_study.py", "src/ordinal_release.py", "src/models/ordinal_model.py",
                            "src/pretraining_study.py", "src/control_study.py", "configs/five_family_selection.json"}
                self.assertTrue(required.issubset(archive.namelist()))

    def test_release_and_development_selection_have_separate_records(self):
        def save(name, record):
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record))
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            refs = json.loads((CONFIG_DIR / "pretraining_references.json").read_text())
            save("environment.json", {"data_sha256": refs["official_inputs_sha256"]})
            candidates = [{"rounds": n, "B03": "0.2200", "B04": "0.2300", "development_mean": "0.22500"}
                          for n in (140, 200, 260, 320, 400)]
            candidates[-1].update(B03="0.2415", B04="0.2308", development_mean="0.23615")
            save("selection.json", {"selected_rounds": 400, "B05_used_to_select_rounds": False,
                                    "candidates": candidates, "winner": candidates[-1]})
            for n in (140, 200, 260):
                save(f"round_{n}/B05/receipt.json", {"scores": {"objective": "0.3100"}})
            save("round_320/B05/receipt.json", {"scores": {"objective": "0.9999"}})
            save("round_400/B05/receipt.json", {"scores": {"objective": "0.3121"}})
            save("round_400/full/config.json", {"model": "ordinal_lightgbm", "num_boost_round": 400})
            save("round_320/full/config.json", json.loads((CONFIG_DIR / "final_selected.json").read_text()))
            report = json.loads(compare_six(out).read_text())
            self.assertEqual(report["selected_capacity"], 320)
            self.assertEqual(report["full_model_dir"], "round_320/full/model")
            self.assertEqual(report["development_selected_rounds"], 400)
            dev = out / "six_family_development_selection.json"
            self.assertEqual(json.loads(dev.read_text())["selected_capacity"], 400)
            save("round_400/B05/receipt.json", {"scores": {"objective": "0.1000"}})
            self.assertEqual(json.loads(compare_six(out).read_text())["selected_capacity"], 320)
            self.assertEqual(json.loads(dev.read_text())["selected_family"], "no_pretrain")
