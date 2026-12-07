"""Check official item and snapshot keys before training and summarize missing inputs."""

import json
from pathlib import Path

import pandas as pd

from .features import SNAPSHOTS
from .inference import TIERS


def _valid_keys(frame, columns, name):
    keys = frame[columns]
    if keys.isna().any().any() or keys.duplicated().any():
        raise ValueError(f"{name} has missing or duplicate keys: {columns}")


def audit(data_dir, out):
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    test_name = "test.csv" if (data_dir / "test.csv").is_file() else "test_public.csv"
    test = pd.read_csv(data_dir / test_name)
    _valid_keys(train, ["item_id"], "train.csv")
    _valid_keys(test, ["item_id"], test_name)
    if train["item_id"].isin(test["item_id"]).any():
        raise ValueError("The training and prediction tables have overlapping item IDs.")
    if not train["tier"].isin(TIERS).all() or "tier" in test:
        raise ValueError("Expected known training labels and an unlabeled prediction table.")
    items = pd.concat([train.drop(columns="tier"), test], ignore_index=True)
    if items["listing_batch"].isna().any():
        raise ValueError("Missing listing batch prevents time-based validation.")
    coverage = {}
    for filename, entity, _ in SNAPSHOTS:
        snapshot = pd.read_csv(data_dir / filename, usecols=[entity, "batch"])
        _valid_keys(snapshot, [entity, "batch"], filename)
        available = pd.MultiIndex.from_frame(snapshot[[entity, "batch"]])
        required = pd.MultiIndex.from_frame(items[[entity, "listing_batch"]])
        coverage[filename] = int((~required.isin(available)).sum())

    batches = {}
    for batch, rows in items.groupby("listing_batch", sort=True):
        batches[str(batch)] = {
            "items": len(rows),
            "missing_price": int(rows.price.isna().sum()),
            "missing_attribute_text": int(rows.attr_vals.fillna("").str.strip().eq("").sum()),
        }
    report = {
        "train_rows": len(train), "prediction_rows": len(test), "batches": batches,
        "items_without_matching_snapshot": coverage,
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out
