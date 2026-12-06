"""Official offline prediction entry point for a packaged model."""

import argparse
import os
from pathlib import Path


def main():
    # Set thread counts before importing numerical libraries.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    from src.inference import predict_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    predict_file(args.data_dir, Path(__file__).resolve().parent / "model", args.out)


if __name__ == "__main__":
    main()
