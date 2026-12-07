"""Score unlabeled items with the packaged ordinal LightGBM candidate."""

import argparse
import os
from pathlib import Path


def run_prediction(data_dir, model_dir, out, *, public_fallback=False):
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    import pandas as pd
    from src.models.ordinal_model import predict_frame, write_predictions

    data_dir = Path(data_dir)
    items_path = data_dir / "test.csv"
    if public_fallback and not items_path.is_file():
        items_path = data_dir / "test_public.csv"
    predictions = predict_frame(pd.read_csv(items_path), data_dir, Path(model_dir))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_predictions(predictions, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run_prediction(args.data_dir, Path(__file__).resolve().parent / "model", args.out)


if __name__ == "__main__":
    main()
