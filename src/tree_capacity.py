"""Train one full XGBoost model and export five independently runnable prefixes."""

import csv
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


ROUNDS = (140, 200, 260, 320, 400)
COLUMNS = ("rounds", "trees", "leaves", "splits", "status", "model_dir")
ASSETS = ("model/xgboost.ubj", "model/features.json", "model/manifest.json", "config.json", "training_metrics.json")


def _training_rows(path):
    batches = set()
    count = 0
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            batches.add(row["listing_batch"])
            count += 1
    if batches != {"B01", "B02", "B03", "B04", "B05"}:
        raise ValueError("Tree capacity training requires all five labeled batches B01 to B05")
    return count


def _checksums(folder):
    from .tune import _hash_file

    paths = ["summary.csv"] + [f"round_{n}/{name}" for n in ROUNDS for name in ASSETS]
    return {name: _hash_file(folder / name) for name in paths}


def _is_current(folder, signature):
    from .tune import _read

    try:
        receipt = _read(folder / "tree_capacity_receipt.json")
        return receipt["signature"] == signature and receipt["assets"] == _checksums(folder)
    except (FileNotFoundError, KeyError, ValueError, TypeError):
        return False


def _publish(export, dest):
    # Stage on the output filesystem before swapping folders. Keep additional local
    # files (e.g. evaluation notes) across a refresh of the generated artifacts.
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "new"
        old = Path(tmp) / "previous"
        if dest.exists():
            shutil.copytree(dest, staged)
        shutil.copytree(export, staged, dirs_exist_ok=True)
        if dest.exists():
            dest.rename(old)
        try:
            staged.rename(dest)
        except BaseException:
            if old.exists() and not dest.exists():
                old.rename(dest)
            raise


def train_tree_capacities(data_dir, output_dir, config_path=None):
    """Return tree_capacity/summary.csv after publishing all five prefixes together.

    Paths in the summary are relative to its parent directory. The recorded time is for
    the shared full fit; the smaller prefixes do not require separate training runs.
    """
    from .models.xgboost_model import save_prefixes
    from .train import CONFIG_DIR, train_model
    from .tune import _environment, _hash_file, _json, _merge_config, _read, _writer_lock

    data_dir = Path(data_dir)
    outputs = Path(output_dir)
    outputs.mkdir(parents=True, exist_ok=True)
    dest = outputs / "tree_capacity"
    training_rows = _training_rows(data_dir / "train.csv")
    default = _read(CONFIG_DIR / "xgboost.json")
    selected = _read(config_path or CONFIG_DIR / "xgboost_selected.json")
    config = _merge_config(default, selected, "xgboost")
    config["num_boost_round"] = ROUNDS[-1]

    # The local scratch disk also supports the native exporter's hard-link operation
    # when the output folder lives on a Google Drive mount.
    with _writer_lock(outputs), TemporaryDirectory() as tmp:
        src = Path(__file__).resolve().parent
        modules = ("tree_capacity.py", "train.py", "data.py", "features.py", "history.py",
                   "inference.py", "models/xgboost_model.py")
        inputs = ("train.csv", "shop_hist_monthly.csv", "category_trend.csv")
        signature = {"config": config, "runtime": _environment("xgboost"),
                     "source": {name: _hash_file(src / name) for name in modules},
                     "inputs": {name: _hash_file(data_dir / name) for name in inputs}}
        if _is_current(dest, signature):
            return dest / "summary.csv"
        work = Path(tmp)
        requested = work / "config.json"
        requested.write_text(_json(config), encoding="utf-8")
        started = perf_counter()
        source = train_model("xgboost", data_dir, work / "fit", requested, val_batch=None)
        duration = perf_counter() - started
        export = work / "tree_capacity"
        models = {n: export / f"round_{n}" / "model" for n in ROUNDS}
        stats = save_prefixes(source, models)
        with (export / "summary.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            for n, model_dir in models.items():
                for filename in ("features.json", "manifest.json"):
                    shutil.copyfile(source / filename, model_dir / filename)
                sizes = {"rounds": n, "trees": stats[n]["tree_count"], "leaves": stats[n]["leaf_count"],
                         "splits": stats[n]["split_count"]}
                prefix_config = dict(config, num_boost_round=n)
                metrics = dict(sizes, device="cpu", shared_fit_rounds=ROUNDS[-1],
                               shared_fit_wall_seconds=duration, training_rows=training_rows)
                (model_dir.parent / "config.json").write_text(_json(prefix_config), encoding="utf-8")
                (model_dir.parent / "training_metrics.json").write_text(_json(metrics), encoding="utf-8")
                writer.writerow(dict(sizes, status="ok", model_dir=model_dir.relative_to(export).as_posix()))
        receipt = {"signature": signature, "assets": _checksums(export)}
        (export / "tree_capacity_receipt.json").write_text(_json(receipt), encoding="utf-8")
        _publish(export, dest)
    return dest / "summary.csv"
