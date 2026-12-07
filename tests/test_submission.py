"""Regression tests for the official submission contract."""

import csv
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from src.inference import submission_frame
import src.package as packaging
from src.package import (
    package_capacities, package_capacity_collection, package_model, package_source,
    package_tree_capacities,
)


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
            for name in ("features.json", "xgboost.ubj",
                         "truth.csv", "train.csv", "submission.csv", "training.log"):
                (model_dir / name).write_bytes(b"test content")
            np.savez(model_dir / "tjepa_resnet.npz", metadata=json.dumps({"config": {"pretrain_epochs": 6}}))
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
                            "src/inference.py", "src/history.py", "src/models/__init__.py", "src/models/" + module,
                            "model/manifest.json", "model/features.json", "model/" + weight,
                        })
                        self.assertEqual(archive.read("model/" + weight), (model_dir / weight).read_bytes())
                        self.assertEqual(json.loads(archive.read("model/manifest.json"))["model"], model)

    def test_no_pretraining_package_uses_weight_metadata_and_is_reproducible(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            (model / "features.json").write_text("{}")
            manifest = model / "manifest.json"
            manifest.write_text('{"model":"tjepa_resnet"}')
            cfg = {"embedding_dim": 32, "resnet_epochs": 12, "finetune_epochs": 3, "pretrain_epochs": 0}
            np.savez(model / "tjepa_resnet.npz", metadata=json.dumps({"config": cfg}))
            first = package_model(model, root / "package.zip").read_bytes()
            os.utime(manifest, (1_000_000_000, 1_000_000_000))
            self.assertEqual(package_model(model, root / "other.zip").read_bytes(), first)
            with ZipFile(io.BytesIO(first)) as archive:
                note = archive.read("RUN.md").decode("utf-8")
                self.assertIn("无 JEPA 预训练", note)
                self.assertIn("宽度为 32", note)
                self.assertEqual(archive.read("model/manifest.json"), manifest.read_bytes())
                self.assertEqual(archive.read("predict.py"), (packaging.PROJECT_ROOT / "predict.py").read_bytes())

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


class ReviewSourceTests(unittest.TestCase):
    def test_source_includes_training_and_excludes_runtime_artifacts(self):
        with TemporaryDirectory() as tmp:
            path = package_source(Path(tmp) / "review_source.zip")
            with ZipFile(path) as archive:
                members = set(archive.namelist())
                required = {
                    "main.py", "predict.py", "README.md", "src/train.py", "src/models/tjepa.py",
                    "src/models/neural_inference.py", "src/models/xgboost_model.py",
                    "src/models/tabular_resnet.py", "src/package.py",
                    "configs/xgboost.json", "configs/tjepa_resnet.json", "tests/test_submission.py",
                    "docs/technical_report.md", "docs/data_and_evaluation.md",
                    "requirements.txt", "requirements-train.txt", "notebooks/colab_experiments.ipynb",
                }
                self.assertFalse(required - members, required - members)
                self.assertFalse(any(name.startswith((".git", "data/", "model/", "outputs/"))
                                     for name in members))
                self.assertNotIn("docs/ai_collaboration.md", members)

    def test_source_scrubs_executed_notebook_and_preserves_original(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in packaging.REVIEW_FILES:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            notebook = root / "notebooks/colab_experiments.ipynb"
            dirty = {
                "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"widgets": {"state": "private"}},
                "cells": [{
                    "cell_type": "code", "source": ["print(1)"], "execution_count": 99,
                    "metadata": {"colab": {"base_uri": "private"}}, "outputs": ["private"],
                }, {
                    "cell_type": "markdown", "source": ["# Demo"], "metadata": {},
                    "attachments": {"private.png": "private"},
                }],
            }
            notebook.write_text(json.dumps(dirty), encoding="utf-8")
            with patch.object(packaging, "PROJECT_ROOT", root):
                path = package_source(root / "outputs/review.zip")
                before = path.read_bytes()
                package_source(path)
                self.assertEqual(path.read_bytes(), before)
            with ZipFile(path) as archive:
                raw = archive.read("notebooks/colab_experiments.ipynb")
                cells = json.loads(raw)["cells"]
            self.assertNotIn(b"private", raw)
            self.assertEqual(cells[0]["outputs"], [])
            self.assertIsNone(cells[0]["execution_count"])
            self.assertEqual(cells[0]["source"], ["print(1)"])
            self.assertEqual(json.loads(notebook.read_text(encoding="utf-8")), dirty)


class CapacityPackageTests(unittest.TestCase):
    def setUp(self):
        from src.capacity import COLUMNS, SIZES

        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.summary = self.root / "summary.csv"
        self.archive = self.root / "download.zip"
        self.columns = COLUMNS
        self.rows = []
        for width, name in SIZES.items():
            run = self.root / name / "tjepa_resnet" / "full"
            model = run / "model"
            model.mkdir(parents=True)
            (model / "manifest.json").write_text('{"model":"tjepa_resnet"}')
            (model / "features.json").write_text("{}")
            np.savez(model / "tjepa_resnet.npz", metadata=json.dumps({"config": {"embedding_dim": width, "pretrain_epochs": 6}}))
            (run / "config.json").write_text(json.dumps({"embedding_dim": width}))
            (run / "training_metrics.json").write_text('{"device":"cpu"}')
            (run / "train.csv").write_text("never archive")
            self.rows.append(dict(name=name, embedding_dim=width, status="ok",
                                  model_dir=model.relative_to(self.root).as_posix()))

    def write_rows(self, rows):
        with self.summary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.columns)
            writer.writeheader()
            writer.writerows(rows)

    def test_download_covers_five_runnable_packages_config_metrics_and_summary(self):
        self.write_rows(self.rows)
        package_capacities(self.summary, self.archive)
        with ZipFile(self.archive) as archive:
            expected = {"summary.csv"}
            for row in self.rows:
                width = row["embedding_dim"]
                prefix = f"width_{width}/"
                expected.update(prefix + name for name in
                                ("team_pkg.zip", "config.json", "training_metrics.json"))
                self.assertEqual(json.loads(archive.read(prefix + "config.json"))["embedding_dim"], width)
                with ZipFile(io.BytesIO(archive.read(prefix + "team_pkg.zip"))) as team:
                    self.assertIn("predict.py", team.namelist())
                    self.assertEqual(team.read("model/tjepa_resnet.npz"),
                                     (self.root / row["model_dir"] / "tjepa_resnet.npz").read_bytes())
                    self.assertFalse(any(n.endswith(".csv") for n in team.namelist()))
            self.assertEqual(set(archive.namelist()), expected)
            self.assertEqual(archive.read("summary.csv"), self.summary.read_bytes())

    def test_partial_duplicate_foreign_or_missing_artifacts_preserve_existing_zip(self):
        self.archive.write_bytes(b"previous successful archive")
        for bad in (self.rows[:-1], self.rows[:-1] + self.rows[:1],
                    self.rows[:-1] + [dict(self.rows[-1], status="running")],
                    self.rows[:-1] + [dict(self.rows[-1], model_dir="../outside/model")]):
            with self.subTest(row=bad[-1]):
                self.write_rows(bad)
                with self.assertRaises(ValueError):
                    package_capacities(self.summary, self.archive)
                self.assertEqual(self.archive.read_bytes(), b"previous successful archive")
        self.write_rows(self.rows)
        weight = self.root / self.rows[-1]["model_dir"] / "tjepa_resnet.npz"
        weight.unlink()
        with self.assertRaises(ValueError):
            package_capacities(self.summary, self.archive)
        weight.symlink_to(self.summary)
        with self.assertRaises(ValueError):
            package_capacities(self.summary, self.archive)
        self.assertEqual(self.archive.read_bytes(), b"previous successful archive")

    def tree_summary(self):
        from src.tree_capacity import COLUMNS, ROUNDS

        root = self.root / "tree_capacity"
        root.mkdir()
        rows = []
        for rounds in ROUNDS:
            run = root / f"round_{rounds}"
            model = run / "model"
            model.mkdir(parents=True)
            metrics = dict(rounds=rounds, trees=rounds * 5, leaves=rounds * 15, splits=rounds * 10)
            rows.append(dict(metrics, status="ok", model_dir=model.relative_to(root).as_posix()))
            (model / "manifest.json").write_text('{"model":"xgboost"}')
            (model / "features.json").write_text("{}")
            (model / "xgboost.ubj").write_bytes(f"weights-{rounds}".encode())
            (run / "config.json").write_text(json.dumps({"num_boost_round": rounds}))
            (run / "training_metrics.json").write_text(json.dumps(metrics))
        summary = root / "summary.csv"
        with summary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        return summary

    def test_ten_models_keep_separate_summaries_and_direct_weights(self):
        self.write_rows(self.rows)
        neural_zip = package_capacities(self.summary, self.archive)
        tree_summary = self.tree_summary()
        tree_zip = package_tree_capacities(tree_summary, self.root / "trees.zip")
        collection = package_capacity_collection(neural_zip, tree_zip, self.root / "all.zip")
        with ZipFile(collection) as combined:
            self.assertEqual(len(combined.namelist()), 32)
            for family, bundle in (("tjepa_resnet", neural_zip), ("xgboost", tree_zip)):
                with ZipFile(bundle) as original:
                    for name in original.namelist():
                        self.assertEqual(combined.read(f"{family}/{name}"), original.read(name))
            self.assertEqual(combined.read("xgboost/summary.csv"), tree_summary.read_bytes())
            for rounds in (140, 200, 260, 320, 400):
                member = f"xgboost/round_{rounds}/team_pkg.zip"
                with ZipFile(io.BytesIO(combined.read(member))) as team:
                    self.assertIn("predict.py", team.namelist())
                    self.assertEqual(team.read("model/xgboost.ubj"), f"weights-{rounds}".encode())

        previous = collection.read_bytes()
        with ZipFile(tree_zip, "a") as extra:
            extra.writestr("train.csv", "not a submission file")
        with self.assertRaises(ValueError):
            package_capacity_collection(neural_zip, tree_zip, collection)
        self.assertEqual(collection.read_bytes(), previous)

    def test_tree_counts_must_match_summary(self):
        summary = self.tree_summary()
        metrics = summary.parent / "round_400" / "training_metrics.json"
        data = json.loads(metrics.read_text())
        metrics.write_text(json.dumps(dict(data, trees=1995)))
        with self.assertRaisesRegex(ValueError, "Tree counts"):
            package_tree_capacities(summary, self.archive)
        self.assertFalse(self.archive.exists())
