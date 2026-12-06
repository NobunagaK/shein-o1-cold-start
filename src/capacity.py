"""Fit the five T-JEPA history/fine-tuning configurations on all labeled batches."""

import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .train import CONFIG_DIR, train_model
from .tune import MODEL_SOURCES, _candidates, _environment, _hash_file, _json, _read, _write, _writer_lock


MODEL = "tjepa_resnet"
SIZES = {
    16: "rolling_history_finetune",
    32: "history_finetune_width32",
    48: "history_finetune_width48",
    64: "gpu_width64",
    96: "gpu_width96",
}
TRAIN_INPUTS = ("train.csv", "shop_hist_monthly.csv", "category_trend.csv")
TRAIN_SOURCES = (
    "capacity.py", "train.py", "data.py", "features.py", "history.py", "inference.py",
    *MODEL_SOURCES[MODEL],
)
ASSETS = ("config.json", "training_metrics.json", "model/manifest.json", "model/features.json", "model/tjepa_resnet.npz")
METRICS = ("inference_parameters", "training_wall_seconds", "device", "device_name", "peak_allocated_vram_bytes")
COLUMNS = ("name", "embedding_dim", "status", "model_dir", *METRICS, "error")


def _summary(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    _write(path, buf.getvalue())


def _training_context(data_dir):
    batches = set(pd.read_csv(data_dir / "train.csv", usecols=["listing_batch"])["listing_batch"])
    expected = {"B01", "B02", "B03", "B04", "B05"}
    if batches != expected:
        raise ValueError("Capacity training needs train.csv containing all and only batches B01 to B05")
    src = Path(__file__).resolve().parent
    return {
        "model": MODEL,
        "batches": sorted(expected),
        "inputs": {name: _hash_file(data_dir / name) for name in TRAIN_INPUTS},
        "source": {name: _hash_file(src / name) for name in TRAIN_SOURCES},
        "runtime": _environment(MODEL),
    }


def _cache_matches(run, signature):
    try:
        receipt = _read(run / "capacity_receipt.json")
        return receipt["signature"] == signature and receipt["assets"] == {
            name: _hash_file(run / name) for name in ASSETS
        }
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return False


def train_capacities(data_dir, output_dir, widths=None):
    """Return the summary path. By default all five widths run, in ascending order.

    A subset starts only the requested fits, and also lists already verified fits of other
    widths. Paths in the summary are relative to the directory holding the summary.
    """
    selected = set(SIZES if widths is None else widths)
    if not selected or not selected.issubset(SIZES):
        raise ValueError(f"Choose one or more of the supported widths: {list(SIZES)}")
    data_dir = Path(data_dir)
    base = _read(CONFIG_DIR / (MODEL + ".json"))
    configs = dict(_candidates(base, CONFIG_DIR / "tjepa_search_gpu.json", None, MODEL))
    for width, name in SIZES.items():
        cfg = configs[name]
        if cfg["embedding_dim"] != width or not cfg["history_priors"] or cfg["finetune_epochs"] <= 0:
            raise ValueError(f"{name} must enable history, fine-tuning and an embedding width of {width}")
    folder = Path(output_dir) / "capacity"
    folder.mkdir(parents=True, exist_ok=True)
    summary = folder / "summary.csv"
    with _writer_lock(folder):
        rows = [{"name": name, "embedding_dim": width, "status": "pending"} for width, name in SIZES.items()]
        _summary(summary, rows)
        context = _training_context(data_dir)
        for row in rows:
            name = row["name"]
            config = configs[name]
            candidate = folder / name
            run = candidate / MODEL / "full"
            signature = dict(context, config=config)
            try:
                cached = _cache_matches(run, signature)
                if not cached and row["embedding_dim"] not in selected:
                    continue
                if not cached:
                    row["status"] = "running"
                    _summary(summary, rows)
                    candidate.mkdir(parents=True, exist_ok=True)
                    with TemporaryDirectory(dir=candidate) as tmp:
                        requested = Path(tmp) / "requested.json"
                        _write(requested, _json(config))
                        train_model(MODEL, data_dir, candidate, requested, val_batch=None)
                measured = _read(run / "training_metrics.json")
                for key in METRICS[:-1]:
                    row[key] = measured[key]
                if measured["device"].startswith("cuda"):
                    row["peak_allocated_vram_bytes"] = measured["peak_allocated_vram_bytes"]
                if not cached:
                    assets = {asset: _hash_file(run / asset) for asset in ASSETS}
                    _write(run / "capacity_receipt.json", _json({"signature": signature, "assets": assets}))
                row.update(status="ok", model_dir=(run / "model").relative_to(folder).as_posix())
            except KeyboardInterrupt:
                row["status"] = "interrupted"
                _summary(summary, rows)
                raise
            except Exception as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                print(f"{name}: {row['error']}", flush=True)
            _summary(summary, rows)
        if any(row["status"] == "failed" for row in rows):
            raise RuntimeError(f"Capacity training had a failed fit; see {summary} and rerun to resume")
    return summary
