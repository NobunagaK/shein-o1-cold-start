"""Read the official item tables and form a forward-only validation split."""

from pathlib import Path

import pandas as pd


def load_split(data_dir, val_batch=None):
    """Return labeled training rows and unlabeled prediction rows, in source order."""
    data_dir = Path(data_dir)
    items = pd.read_csv(data_dir / "train.csv")
    if "tier" not in items:
        raise ValueError("train.csv must contain the tier labels")
    if val_batch is None:
        test_path = data_dir / "test.csv"
        if not test_path.is_file():
            test_path = data_dir / "test_public.csv"
        test = pd.read_csv(test_path)
        return items, test.drop(columns="tier", errors="ignore")

    batches = items["listing_batch"]
    train = items.loc[batches < val_batch]
    test = items.loc[batches == val_batch]
    if train.empty or test.empty:
        raise ValueError(f"{val_batch} requires both earlier training rows and validation rows")
    return train.reset_index(drop=True), test.drop(columns="tier").reset_index(drop=True)
