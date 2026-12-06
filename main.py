"""Develop, validate and package an O1 cold-start model."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("train", "validate"):
        action = actions.add_parser(name)
        action.add_argument("--model", required=True, choices=("xgboost", "tjepa_resnet"))
        action.add_argument("--data-dir", required=True, type=Path)
        action.add_argument("--output-dir", type=Path, default=Path("outputs"))
        action.add_argument("--config", type=Path)
        if name == "validate":
            action.add_argument("--val-batch", default="B05", choices=("B02", "B03", "B04", "B05"))
    predict = actions.add_parser("predict")
    predict.add_argument("--data-dir", required=True, type=Path)
    for action in (predict, actions.add_parser("package")):
        action.add_argument("--model-dir", required=True, type=Path)
        action.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.action in ("train", "validate"):
        from src.train import train_model

        print(train_model(args.model, args.data_dir, args.output_dir, args.config, getattr(args, "val_batch", None)))
    elif args.action == "predict":
        from src.inference import predict_file

        predict_file(args.data_dir, args.model_dir, args.out)
    else:
        from src.package import package_model

        print(package_model(args.model_dir, args.out))


if __name__ == "__main__":
    main()
