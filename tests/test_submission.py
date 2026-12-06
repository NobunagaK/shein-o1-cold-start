"""Regression tests for the official submission contract."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from src.inference import submission_frame
from src.package import package_model


class SubmissionFormatTests(unittest.TestCase):
    def test_gain_cost_and_tie_for_five_one_hot_tiers(self):
        # Rows and probability columns are both D, C, B, A, S.
        ids = ["z", "y", "x", "w", "v"]
        submission = submission_frame(ids, np.eye(5))

        self.assertEqual(list(submission.columns), ["item_id", "score", "decision"])
        self.assertEqual(submission["item_id"].tolist(), ids)
        np.testing.assert_allclose(submission["score"], np.array([0, 1, 3, 7, 15]) / 15)
        self.assertEqual(submission["decision"].tolist(), ["驳回", "驳回", "放行", "放行", "放行"])

    def test_pass_decision_uses_expected_cost_independently_of_score(self):
        # Allowing costs 3.2 while rejecting costs 2.4, despite nonzero S probability.
        # With 40% A the score stays below .5 but allowing now costs less.
        probabilities = np.array([[.8, 0, 0, 0, .2], [.6, 0, 0, .4, 0]])
        submission = submission_frame(["one", "two"], probabilities)
        self.assertEqual(submission["decision"].tolist(), ["驳回", "放行"])


class SubmissionPackageTests(unittest.TestCase):
    def test_archive_includes_only_chosen_model_and_inference_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "training_artifacts"
            model_dir.mkdir()
            for name in ("features.json", "xgboost.ubj", "tjepa_resnet.npz",
                         "truth.csv", "train.csv", "submission.csv", "training.log"):
                (model_dir / name).write_bytes(b"test content")
            for model, weight, module in (
                ("xgboost", "xgboost.ubj", "xgboost_model.py"),
                ("tjepa_resnet", "tjepa_resnet.npz", "neural_inference.py"),
            ):
                with self.subTest(model=model):
                    (model_dir / "manifest.json").write_text(json.dumps({"model": model}))
                    path = package_model(model_dir, root / "submission.zip")
                    with ZipFile(path) as archive:
                        self.assertEqual(set(archive.namelist()), {
                            "RUN.md", "predict.py", "src/__init__.py", "src/features.py",
                            "src/inference.py", "src/models/__init__.py", "src/models/" + module,
                            "model/manifest.json", "model/features.json", "model/" + weight,
                        })
                        self.assertEqual(archive.read("model/" + weight), b"test content")
                        self.assertEqual(json.loads(archive.read("model/manifest.json"))["model"], model)

    def test_missing_weight_preserves_previous_submission(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text('{"model":"xgboost"}')
            (root / "features.json").write_text("{}")
            previous = root / "submission.zip"
            previous.write_bytes(b"previous")
            with self.assertRaises(FileNotFoundError):
                package_model(root, previous)
            self.assertEqual(previous.read_bytes(), b"previous")
