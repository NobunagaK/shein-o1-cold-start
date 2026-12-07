"""Reproduce the locked five-size ordinal LightGBM study and generate predictions."""
import argparse
import csv
from decimal import Decimal
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import pandas as pd
if __package__:
    from .models import ordinal_model as model
else:
    import ordinal_model as model


ROUNDS = (140, 200, 260, 320, 400)
FOLDS = ("B03", "B04", "B05", "full")


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def public_items(data_dir):
    preferred = data_dir / "test.csv"
    return preferred if preferred.exists() else data_dir / "test_public.csv"


def make_split(data_dir, fold, temp):
    # Write the source strings to keep exactly the same pandas CSV inference as the original trial.
    with (data_dir / "train.csv").open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    train_path = temp / "train.csv"
    test_path = temp / "test.csv"
    truth_path = temp / "truth.csv"
    train_rows = records if fold == "full" else [r for r in records if r["listing_batch"] < fold]
    val = [] if fold == "full" else [r for r in records if r["listing_batch"] == fold]
    def dump(file, fields, rows):
        with file.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    fields = list(records[0])
    dump(train_path, fields, train_rows)
    if fold == "full":
        test_path = public_items(data_dir)
        truth_path = None
    else:
        dump(test_path, [c for c in fields if c != "tier"], val)
        dump(truth_path, ["item_id", "tier", "group"],
             (dict(item_id=r["item_id"], tier=r["tier"], group=r.get("shop_main_cate", "ALL")) for r in val))
    return train_path, test_path, truth_path


def official_scores(text):
    expressions = {
        "category_ndcg_adj": r"^分层 NDCG 随机归一化\s*:\s*([+\d.-]+)",
        "cold_ndcg_adj": r"^冷启动子分[^\n]*?:\s*([+\d.-]+)",
        "ranking": r"^NDCG 部分[^\n]*=\s*([+\d.-]+)",
        "decision": r"^\s*决策增量（计分）\s*=\s*([+\d.-]+)",
        "objective": r"^客观总分\s*:\s*([+\d.-]+)",
    }
    scores = {key: Decimal(re.search(pat, text, re.MULTILINE).group(1)) for key, pat in expressions.items()}
    assert abs(scores["ranking"] * Decimal(".6") + scores["decision"] * Decimal(".4") - scores["objective"]) < Decimal(".00011")
    return {key: format(value, ".4f") for key, value in scores.items()}


def evaluate(tool, *args):
    return subprocess.check_output([sys.executable, "-B", str(tool), *map(str, args)], text=True)


def run_fold(data_dir, out, fold, reference_dir=None, round_counts=ROUNDS):
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as scratch:
        train_file, test_file, truth_file = make_split(data_dir, fold, Path(scratch))
        train, test = pd.read_csv(train_file), pd.read_csv(test_file)
        batches = sorted(train.listing_batch.unique().tolist())
        matrix, y, schema = model.training_features(train, data_dir)
        test_matrix = model.inference_features(test, data_dir, schema)
        started = time.perf_counter()
        boosters = model.fit_boosters(matrix, y, max(round_counts))
        fit_seconds = time.perf_counter() - started
        if any(b.num_trees() != max(round_counts) for b in boosters):
            raise ValueError("A threshold booster terminated before the maximum number of rounds.")
        for rounds in round_counts:
            base = out / ("round_%d" % rounds)
            base.mkdir(parents=True, exist_ok=True)
            if (base / fold).exists():
                raise FileExistsError("Fold output exists; choose a fresh study output directory: " + str(base / fold))
            with tempfile.TemporaryDirectory(dir=base, prefix="staging-") as stage:
                dest = Path(stage) / fold
                weights = dest / "model"
                model.save_model(weights, schema, boosters, rounds)
                pred = dest / "predictions.csv"
                frame = model.predict_matrix(test.item_id, test_matrix, boosters, rounds)
                model.write_predictions(frame, pred)
                # Exercise the actual portable inference path, including schema and four prefix reloads.
                reloaded = model.predict_frame(test, data_dir, weights)
                if not frame.equals(reloaded):
                    raise ValueError("Saved threshold prefix differs from its training-time prediction.")
                validation = evaluate(data_dir / "validate_submission.py", "--items", test_file, "--pred", pred)
                (dest / "validation.txt").write_text(validation, encoding="utf-8")
                scores = {}
                if truth_file:
                    report = evaluate(data_dir / "evaluate.py", "--truth", truth_file, "--pred", pred,
                                      "--train", train_file, "--items", test_file)
                    (dest / "official_report.txt").write_text(report, encoding="utf-8")
                    scores = official_scores(report)
                if reference_dir and rounds == 140 and fold in ("B04", "B05"):
                    history = reference_dir / "b04" if fold == "B04" else reference_dir
                    reference_sha = digest(history / "pred_ordinal.csv")
                    if digest(pred) != reference_sha:
                        raise ValueError("140-round historical prediction file differs for " + fold)
                config = {"model": "ordinal_lightgbm", "num_boost_round": rounds, "num_thresholds": 4,
                          "thresholds": ["C", "B", "A", "S"], "params": model.PARAMS,
                          "min_df": 25, "max_attribute_terms": 140, "history_priors": False}
                save_json(dest / "config.json", config)
                tree_counts = [sum(1 for s in (weights / ("threshold_%d.txt" % i)).open(encoding="utf-8")
                                   if s.startswith("Tree=")) for i in range(1, 5)]
                assert tree_counts == [rounds] * 4
                receipt = {"model":"ordinal_lightgbm", "fold":fold, "training_batches":batches,
                           "training_rows":len(train), "prediction_rows":len(test), "num_boost_round":rounds,
                           "tree_counts_per_threshold":tree_counts, "trees":sum(tree_counts), "scores":scores,
                           "validated":True, "reloaded_equal":True, f"training_{max(round_counts)}_rounds_seconds":fit_seconds,
                           "train_file_sha256":digest(train_file), "items_file_sha256":digest(test_file),
                           "sha256":{str(p.relative_to(dest)):digest(p) for p in sorted(dest.rglob("*")) if p.is_file()}}
                save_json(dest / "receipt.json", receipt)
                os.replace(dest, base / fold)
            print(fold, rounds, scores.get("objective", "public inference only"), flush=True)
    print(fold, "finished in", round(time.perf_counter()-t0, 2), "seconds", flush=True)


def lock_selection(out):
    results = []
    for n in ROUNDS:
        path = out / ("round_%d" % n)
        pair = [read_json(path / f / "receipt.json")["scores"]["objective"] for f in FOLDS[:2]]
        mean = (Decimal(pair[0]) + Decimal(pair[1])) / 2
        results.append(dict(rounds=n, B03=pair[0], B04=pair[1], development_mean=format(mean, ".5f")))
    winner = max(results, key=lambda r: (Decimal(r["development_mean"]), -r["rounds"]))
    selected = {"model":"ordinal_lightgbm", "selected_rounds":winner["rounds"], "winner":winner,
                "criterion":"B03/B04 equally weighted; exact tie goes to fewer rounds",
                "B05_used_to_select_rounds":False, "earlier_140_round_B05_known":True, "candidates":results}
    save_json(out / "selection.json", selected)
    print("Development lock:", winner, flush=True)
    return selected


def final_table(out):
    selected = read_json(out / "selection.json")
    rows = []
    for d in selected["candidates"]:
        n = d["rounds"]
        folder = out / ("round_%d" % n)
        val = read_json(folder / "B05" / "receipt.json")
        full = read_json(folder / "full" / "receipt.json")
        rows.append({**d, **{"B05_"+k:v for k,v in val["scores"].items()},
                     "selected":n==selected["selected_rounds"], "trees":full["trees"],
                     "full_training_rows":full["training_rows"], "public_rows":full["prediction_rows"],
                     "B06_sha256":full["sha256"]["predictions.csv"]})
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return out / "summary.csv"


def run_study(data_dir, output_dir, reference_dir=None):
    data_dir, out = Path(data_dir), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    reference_dir = Path(reference_dir) if reference_dir else None
    if not (out / "plan.json").exists():
        save_json(out / "plan.json", {"rounds": ROUNDS, "params": model.PARAMS, "development":["B03","B04"],
                                      "selection":"equal mean, tie to fewer rounds", "historical_holdout":"B05",
                                      "public_inference_only":"B06", "earlier_140_round_B05_known":True})
    versions = {p:metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm"]}
    if versions["lightgbm"] != "4.5.0":
        raise ValueError("This experiment uses LightGBM 4.5.0.")
    save_json(out / "environment.json", {"python":sys.version.split()[0], "versions":versions, "device":"CPU",
             "data_sha256":{file:digest(data_dir/file) for file in
                            ["train.csv", public_items(data_dir).name, "shop_hist_monthly.csv", "category_trend.csv",
                             "validate_submission.py", "evaluate.py"]}})
    for fold in FOLDS[:2]:
        run_fold(data_dir, out, fold, reference_dir)
    lock_selection(out)
    for fold in FOLDS[2:]:
        run_fold(data_dir, out, fold, reference_dir)
    return final_table(out)


def main():
    parser = argparse.ArgumentParser(__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    run = command.add_parser("run")
    run.add_argument("--data-dir", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--reference-dir", type=Path)
    predict = command.add_parser("predict")
    predict.add_argument("--data-dir", type=Path, required=True)
    predict.add_argument("--model-dir", type=Path, required=True)
    predict.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run_study(args.data_dir, args.output_dir, args.reference_dir)
    else:
        frame = model.predict_frame(pd.read_csv(public_items(args.data_dir)), args.data_dir, args.model_dir)
        model.write_predictions(frame, args.out)


if __name__ == "__main__":
    main()
