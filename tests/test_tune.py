import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import tune as tuning


class TuningTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        for name in tuning.INPUTS:
            (self.data / name).write_text(name, encoding="utf-8")
        self.search = self.root / "search.json"
        self.candidates = [
            {"name": "base", "params": {}},
            {"name": "other", "params": {"resnet_lr": 0.002}},
        ]
        self.base = {"seed": 39, "resnet_lr": 0.001}
        self.calls = []
        self.bad_lr = None
        self.bad_report = False
        self.runtime = {"version": "1"}
        self.addCleanup(patch.stopall)
        patch.object(tuning, "_environment", side_effect=lambda: self.runtime).start()
        patch.object(tuning, "train_model", side_effect=self.fake_training).start()

    def fake_training(self, model, data_dir, output_dir, config_path, batch):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(config["seed"], 39)
        self.assertIn(batch, ("B03", "B04"))
        lr = config["resnet_lr"]
        self.calls.append((lr, batch))
        if lr == self.bad_lr and batch == "B04":
            raise ArithmeticError("synthetic training failure")
        fold = Path(output_dir) / model / batch
        (fold / "model").mkdir(exist_ok=True, parents=True)
        for name in tuning.ARTIFACTS:
            (fold / name).write_text("fixture", encoding="utf-8")
        score = {"B03": "0.7000", "B04": "-0.1000"}[batch] if lr == 0.001 else "0.4500"
        report = "invalid" if self.bad_report else f"客观总分              : {score}\n"
        (fold / "official_report.txt").write_text(report, encoding="utf-8")
        return fold / "model"

    def run_search(self, limit=None, budget=None):
        self.search.write_text(json.dumps(self.candidates), encoding="utf-8")
        return tuning.tune(self.data, self.root, self.base, self.search, max_trials=limit, budget_minutes=budget)

    def rows(self):
        with (self.root / "tuning" / "leaderboard.csv").open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def test_resume_expand_compare_and_invalidate(self):
        self.run_search(1)
        self.assertEqual(self.calls, [(0.001, "B03"), (0.001, "B04")])
        best = self.run_search()
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(json.loads(best.read_text())["resnet_lr"], 0.002)
        result, second = self.rows()
        self.assertEqual((result["rank"], result["name"], float(result["mean_objective"])),
                         ("1", "other", 0.45))
        self.assertAlmostEqual(float(second["mean_objective"]), 0.3)
        self.assertEqual(set(json.loads(best.read_text())), set(tuning._read(tuning.CONFIG_DIR / "tjepa_resnet.json")))
        self.run_search()
        self.assertEqual(len(self.calls), 4)

        # A partly removed run cannot rank using an orphaned report.
        fold = self.root / "tuning" / result["run"] / tuning.MODEL / "B03"
        (fold / "model" / "tjepa_resnet.npz").unlink()
        self.run_search()
        self.assertEqual(self.calls[4:], [(0.002, "B03")])
        self.runtime["version"] = "2"
        self.run_search(1)
        self.assertEqual(len(self.calls), 7)
        (self.data / "cost_matrix.csv").write_text("updated costs")
        self.run_search(1)
        self.assertEqual(len(self.calls), 9)
        self.base["resnet_epochs"] = 4
        self.run_search(1)
        self.assertEqual(len(self.calls), 11)

    def test_failed_fold_has_no_rank_and_resumes_after_recovery(self):
        self.bad_lr = 0.002
        best = self.run_search()
        self.assertEqual(json.loads(best.read_text())["resnet_lr"], 0.001)
        failed = self.rows()[1]
        self.assertEqual((failed["rank"], failed["mean_objective"], failed["status"]), ("", "", "failed"))
        self.assertIn("synthetic training failure", failed["error"])
        self.bad_lr = None
        self.run_search()
        self.assertEqual(self.calls[4:], [(0.002, "B04")])
        self.assertEqual(self.rows()[0]["name"], "other")

        self.bad_report = True
        self.runtime["version"] = "3"
        with self.assertRaisesRegex(RuntimeError, "No candidate completed"):
            self.run_search()
        self.assertFalse(best.exists())
        self.assertTrue(all(row["rank"] == "" for row in self.rows()))

    def test_time_budget_and_partial_resume(self):
        with patch.object(tuning, "monotonic", side_effect=lambda: 40 * len(self.calls)):
            best = self.run_search(budget=0.1)
            self.assertEqual(self.calls, [(0.001, "B03"), (0.001, "B04")])
            self.assertEqual(json.loads(best.read_text())["resnet_lr"], 0.001)
            row = self.rows()[1]
            self.assertEqual((row["status"], row["rank"], row["B03"]), ("pending", "", ""))

            # Only one new fold fits before the next invocation's deadline.
            self.run_search(budget=0.1)
            self.assertEqual(self.calls[2:], [(0.002, "B03")])
            row = self.rows()[1]
            self.assertEqual((row["status"], row["mean_objective"], row["B04"]), ("pending", "", ""))
            self.assertTrue(row["B03"])
            self.run_search()
            self.assertEqual(self.calls[3:], [(0.002, "B04")])
            self.assertEqual(self.rows()[0]["name"], "other")

            # Even after running out of time on an intervening trial, count both cached
            # folds of a later candidate and let it win.
            self.candidates.insert(1, {"name": "extra", "params": {"pretrain_epochs": 2}})
            self.run_search(budget=0.1)
            rows = self.rows()
            self.assertEqual([(row["name"], row["status"]) for row in rows],
                             [("other", "ok"), ("base", "ok"), ("extra", "pending")])
            self.assertEqual(len(self.calls), 5)

    def test_invalid_budget(self):
        for bad in (0, -1, float("inf"), float("nan"), True, "1"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "positive finite"):
                self.run_search(budget=bad)

    def test_baseline_and_seed_and_ties(self):
        self.candidates[0]["params"] = {"resnet_lr": 0.002}
        with self.assertRaisesRegex(ValueError, "first candidate"):
            self.run_search()
        self.candidates[0]["params"] = {}
        self.candidates[1]["params"] = {"seed": 42}
        with self.assertRaisesRegex(ValueError, "fixed seed"):
            self.run_search()
        self.candidates[1]["params"] = {"resnet_epochs": 1}
        self.run_search()
        self.assertEqual([r["name"] for r in self.rows()], ["base", "other"])


if __name__ == "__main__":
    unittest.main()
