"""Offline O1 inference using ordinal LightGBM scores and T-JEPA decisions."""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def combine(ranking, decisions):
    """Preserve native score precision and join decisions to the ranking's product IDs."""
    ids = ranking["item_id"]
    other = decisions.set_index("item_id")["decision"]
    if (ids.isna().any() or not ids.is_unique or other.index.hasnans or not other.index.is_unique
            or len(ids) != len(other) or not ids.isin(other.index).all()):
        raise ValueError("The two predictors must return the same set of unique, nonmissing item IDs")
    output = ranking[["item_id", "score"]].copy()
    output["decision"] = list(other.reindex(ids))
    return output


def run_prediction(data_dir, model_dir, output, *, public_fallback=False):
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    import pandas as pd
    from src.inference import predict_frame as predict_decisions
    from src.models.ordinal_model import predict_frame as predict_scores, write_predictions

    data_dir, model_dir, output = Path(data_dir), Path(model_dir), Path(output)
    item_file = data_dir / "test.csv"
    if public_fallback and not item_file.is_file():
        item_file = data_dir / "test_public.csv"
    items = pd.read_csv(item_file)
    scores = predict_scores(items, data_dir, model_dir / "score")
    decisions = predict_decisions(items, data_dir, model_dir / "decision")
    result = combine(scores, decisions)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        write_predictions(result, staged)
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run_prediction(args.data_dir, Path(__file__).resolve().parent / "model", args.out)


if __name__ == "__main__":
    main()
