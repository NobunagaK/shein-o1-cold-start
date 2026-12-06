"""Select a T-JEPA configuration using equal-weight official B03 and B04 scores."""

import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import sys
from contextlib import contextmanager
from decimal import Decimal
from importlib import metadata
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

from .train import CONFIG_DIR, train_model


MODEL = "tjepa_resnet"
FOLDS = ("B03", "B04")
INPUTS = ("train.csv", "shop_hist_monthly.csv", "category_trend.csv", "evaluate.py", "cost_matrix.csv")
SOURCES = (
    "tune.py", "train.py", "data.py", "features.py", "inference.py", "evaluate.py",
    "models/neural_inference.py", "models/tjepa.py", "models/tabular_resnet.py",
)
ARTIFACTS = (
    "official_report.txt", "predictions.csv", "config.json", "training_metrics.json", "model/manifest.json",
    "model/features.json", "model/tjepa_resnet.npz",
)
TOTAL = re.compile(r"^\s*客观总分\s*[:：]\s*([+-]?\d+(?:\.\d+)?)\s*$", re.MULTILINE)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _write(path, text):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_bytes(text.encode("utf-8"))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _environment():
    versions = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "torch"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    info = {"python": sys.version, "platform": platform.platform(), "packages": versions}
    if versions["torch"] is not None:
        import torch

        info["cuda_version"] = torch.version.cuda
        info["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return info


def _context(data_dir, base):
    src = Path(__file__).resolve().parent
    sources = SOURCES + (("history.py",) if (src / "history.py").is_file() else ())
    return {
        "base_config": base,
        "validation": {"folds": FOLDS, "aggregation": "equal mean of printed official scores"},
        "runtime": _environment(),
        "src": {name: _hash_file(src / name) for name in sources},
        "inputs": {name: _hash_file(data_dir / name) for name in INPUTS},
    }


@contextmanager
def _writer_lock(folder):
    # OS releases the lock after a kernel restart, so failed Colab jobs can resume.
    with (folder / ".tuning.lock").open("a+b") as file:
        try:
            if os.name == "nt":
                import msvcrt

                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as exc:
            raise RuntimeError(f"Another tuning run is writing to {folder}") from exc
        yield


def _candidates(base, search_path, max_trials):
    entries = _read(search_path)
    if not isinstance(entries, list) or not entries:
        raise ValueError("The search JSON must be a nonempty list of name/params objects")
    if max_trials is not None and (type(max_trials) is not int or max_trials < 1):
        raise ValueError("max_trials must be a positive integer")
    candidates = {}
    for index, entry in enumerate(entries):
        name = entry["name"]
        params = entry["params"]
        if not isinstance(name, str) or not name.strip() or name in candidates:
            raise ValueError("Each candidate must have a unique, nonempty name")
        if not isinstance(params, dict) or set(params) - set(base):
            raise ValueError(f"Unknown parameters or invalid params for {name}")
        config = dict(base, **params)
        if config["seed"] != base["seed"]:
            raise ValueError("All candidates must use the fixed seed in the base configuration")
        if index == 0 and config != base:
            raise ValueError("The first candidate must reproduce the base configuration")
        candidates[name] = config
    return list(candidates.items())[:max_trials]


def _official_score(fold):
    matches = TOTAL.findall((fold / "official_report.txt").read_text(encoding="utf-8"))
    if len(matches) != 1:
        raise ValueError(f"Expected one official objective score in {fold / 'official_report.txt'}")
    return Decimal(matches[0])


def _cache_valid(fold):
    try:
        receipt = _read(fold / "checksums.json")
        return receipt == {name: _hash_file(fold / name) for name in ARTIFACTS}
    except (FileNotFoundError, ValueError, UnicodeDecodeError):
        return False


def _run_fold(data_dir, trial, batch, deadline):
    fold = trial / MODEL / batch
    if not _cache_valid(fold):
        if deadline is not None and monotonic() >= deadline:
            return None
        train_model(MODEL, data_dir, trial, trial / "config.json", batch)
        score = _official_score(fold)
        _write(fold / "checksums.json", _json({name: _hash_file(fold / name) for name in ARTIFACTS}))
        return score
    return _official_score(fold)


def _leaderboard(path, rows):
    # Python's stable sort resolves a tie using the original candidate (JSON) order.
    complete = sorted((r for r in rows if r["status"] == "ok"), key=lambda r: -r["mean_objective"])
    other = [r for r in rows if r["status"] != "ok"]
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=["rank", "name", "status", *FOLDS, "mean_objective", "elapsed_seconds", "run", "error"])
    writer.writeheader()
    for rank, row in enumerate(complete, 1):
        writer.writerow(dict(row, rank=rank))
    writer.writerows(other)
    _write(path, buf.getvalue())
    return complete


def tune(data_dir, output_dir, base_config, search_path, max_trials=None, budget_minutes=None):
    """Always finish the baseline. After the deadline reuse caches but start no new folds.

    An in-flight fold finishes normally. Only complete candidates can win. Elapsed seconds
    on the leaderboard measure the time spent on each candidate in this invocation.
    """
    deadline = None
    if budget_minutes is not None:
        if (isinstance(budget_minutes, bool) or not isinstance(budget_minutes, (int, float))
                or not math.isfinite(budget_minutes) or budget_minutes <= 0):
            raise ValueError("budget_minutes must be a positive finite number")
        deadline = monotonic() + 60 * budget_minutes
    data_dir = Path(data_dir)
    default = _read(CONFIG_DIR / (MODEL + ".json"))
    overrides = base_config or {}
    if not isinstance(overrides, dict):
        overrides = _read(overrides)
    if set(overrides) - set(default):
        raise ValueError("The base configuration contains unknown parameters")
    base = dict(default, **overrides)
    candidates = _candidates(base, search_path, max_trials)
    tuning = Path(output_dir) / "tuning"
    tuning.mkdir(parents=True, exist_ok=True)
    with _writer_lock(tuning):
        # Publish the winner only after processing the current request, so a failed or
        # interrupted replacement cannot leave a previous search's winner looking current.
        best_path = tuning / "best_config.json"
        best_path.unlink(missing_ok=True)
        rows = [{"name": name, "status": "pending"} for name, _ in candidates]
        board = tuning / "leaderboard.csv"
        _leaderboard(board, rows)
        context = _context(data_dir, base)
        for index, (row, (name, config)) in enumerate(zip(rows, candidates)):
            started = monotonic()
            signature = dict(context, config=config)
            key = hashlib.sha256(_json(signature).encode("utf-8")).hexdigest()
            trial = tuning / "runs" / key
            trial.mkdir(parents=True, exist_ok=True)
            _write(trial / "signature.json", _json(signature))
            _write(trial / "config.json", _json(config))
            row["run"] = trial.relative_to(tuning).as_posix()
            try:
                for batch in FOLDS:
                    score = _run_fold(data_dir, trial, batch, None if index == 0 else deadline)
                    if score is not None:
                        row[batch] = score
                if all(batch in row for batch in FOLDS):
                    row["mean_objective"] = sum(row[b] for b in FOLDS) / len(FOLDS)
                    row["status"] = "ok"
            except Exception as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                print(f"{name}: {row['error']}", flush=True)
            row["elapsed_seconds"] = round(monotonic() - started, 3)
            complete = _leaderboard(board, rows)
        if not complete:
            raise RuntimeError(f"No candidate completed both validation folds; see {board}")
        winner = complete[0]
        _write(best_path, (tuning / winner["run"] / "config.json").read_text(encoding="utf-8"))
    return best_path
