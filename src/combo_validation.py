"""Score a combined archived or retrained validation fold with the official evaluator."""
import argparse
from pathlib import Path

import pandas as pd

from .combo_entry import combine
from .data import load_split
from .evaluate import evaluate
from .models.ordinal_model import write_predictions


def evaluate_fold(data_dir, batch, score_csv, decision_csv, output_dir):
    train, items = load_split(data_dir, batch)
    # Preserve the score exactly as the native tree predictor printed it.
    ranking = pd.read_csv(score_csv, dtype=str)
    decisions = pd.read_csv(decision_csv, dtype=str)
    result = combine(ranking, decisions)
    if set(result["item_id"]) != set(items["item_id"]):
        raise ValueError("Predictions do not cover the selected fold")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction = output_dir / "predictions.csv"
    write_predictions(result, prediction)
    labels = pd.read_csv(Path(data_dir) / "train.csv", usecols=["item_id", "listing_batch", "tier"])
    truth = labels.loc[labels["listing_batch"] == batch, ["item_id", "tier"]]
    return evaluate(data_dir, prediction, train, items, truth, output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--val-batch", required=True, choices=("B03", "B04", "B05"))
    parser.add_argument("--score-csv", required=True, type=Path)
    parser.add_argument("--decision-csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    print(evaluate_fold(args.data_dir, args.val_batch, args.score_csv, args.decision_csv, args.output_dir))
