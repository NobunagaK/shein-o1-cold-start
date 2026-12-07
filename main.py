"""Develop, validate and package an O1 cold-start model."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("train", "validate"):
        action = actions.add_parser(name)
        action.add_argument("--model", required=True, choices=("xgboost", "tjepa_resnet", "ordinal_lightgbm"))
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
    combo = actions.add_parser("package-combo", help="Export 320-round ordinal scores and width-16 T-JEPA decisions")
    combo.add_argument("--score-model-dir", required=True, type=Path)
    combo.add_argument("--decision-model-dir", required=True, type=Path)
    combo.add_argument("--out", required=True, type=Path)
    configs = Path(__file__).resolve().parent / "configs"
    search = actions.add_parser("tune", help="Select model settings on B03 and B04")
    search.add_argument("--model", choices=("xgboost", "tjepa_resnet"), default="tjepa_resnet")
    search.add_argument("--data-dir", required=True, type=Path)
    search.add_argument("--output-dir", type=Path, default=Path("outputs"))
    search.add_argument("--config", type=Path)
    search.add_argument("--search", type=Path)
    search.add_argument("--max-trials", type=int)
    search.add_argument("--budget-minutes", type=float, help="Soft wall-clock budget for the search")
    capacities = actions.add_parser("capacity", help="Train and retain five full-data model sizes")
    capacities.add_argument("--model", choices=("tjepa_resnet", "xgboost"), default="tjepa_resnet")
    capacities.add_argument("--data-dir", required=True, type=Path)
    capacities.add_argument("--output-dir", type=Path, default=Path("outputs"))
    capacities.add_argument("--config", type=Path, help="Fixed XGBoost configuration for the round comparison")
    capacities.add_argument("--widths", nargs="+", type=int, choices=(16, 32, 48, 64, 96),
                            help="Optional subset of embedding widths (default: all five)")
    bundle = actions.add_parser("bundle", help="Combine the two five-model collections")
    bundle.add_argument("--output-dir", type=Path, default=Path("outputs"))
    controls = actions.add_parser("controls", help="Run the optional MLP or FT-Transformer control study")
    controls.add_argument("--model", required=True, choices=("mlp", "ft_transformer"))
    controls.add_argument("--data-dir", required=True, type=Path)
    controls.add_argument("--output-dir", type=Path, default=Path("outputs/control_study"))
    controls.add_argument("--tiers", nargs="+", type=int, choices=range(1, 6), default=(1, 2, 3, 4, 5))
    controls.add_argument("--stage", choices=("development", "selection", "full", "all"), default="all")
    review = actions.add_parser("review-b05", help="Score all five fixed capacities of each family on B05")
    review.add_argument("--data-dir", required=True, type=Path)
    review.add_argument("--output-dir", required=True, type=Path, help="New directory for retrospective results")
    paired = actions.add_parser("pretrain-study", help="Compare five paired encoder sizes and select the final recipe")
    paired.add_argument("--data-dir", required=True, type=Path)
    paired.add_argument("--output-dir", type=Path, default=Path("outputs/pretraining_comparison"))
    ordinal = actions.add_parser("ordinal-study", help="Train and evaluate five fixed ordinal LightGBM capacities")
    ordinal.add_argument("--data-dir", required=True, type=Path)
    ordinal.add_argument("--output-dir", required=True, type=Path)
    ordinal.add_argument("--five-family-selection", type=Path, help="Optional result from a fresh five-family pretrain-study")
    source = actions.add_parser("source", help="Export reproducible project source for review")
    source.add_argument("--out", required=True, type=Path)
    check = actions.add_parser("audit", help="Check keys, time batches and missing inputs")
    check.add_argument("--data-dir", required=True, type=Path)
    check.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.action in ("train", "validate") and args.model == "ordinal_lightgbm":
        from src.ordinal_release import fit_selected

        print(fit_selected(args.data_dir, args.output_dir, args.config, getattr(args, "val_batch", None)))
    elif args.action in ("train", "validate"):
        from src.train import train_model

        print(train_model(args.model, args.data_dir, args.output_dir, args.config, getattr(args, "val_batch", None)))
    elif args.action == "predict":
        manifest = json.loads((args.model_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest["model"] == "ordinal320_tjepa16":
            from src.combo_entry import run_prediction

            run_prediction(args.data_dir, args.model_dir, args.out, public_fallback=True)
        elif manifest["model"] == "ordinal_lightgbm":
            from src.ordinal_entry import run_prediction

            run_prediction(args.data_dir, args.model_dir, args.out, public_fallback=True)
        else:
            from predict import run_prediction

            run_prediction(args.data_dir, args.model_dir, args.out)
    elif args.action == "package-combo":
        from src.combo_package import package_combo

        print(package_combo(args.score_model_dir, args.decision_model_dir, args.out))
    elif args.action == "controls":
        from src.control_study import run_study

        print(run_study(args.model, args.data_dir, args.output_dir, tiers=args.tiers, stage=args.stage))
    elif args.action == "review-b05":
        from src.b05_review import review_b05

        print(review_b05(args.data_dir, args.output_dir))
    elif args.action == "pretrain-study":
        from src.pretraining_study import run_study

        print(run_study(args.data_dir, args.output_dir))
    elif args.action == "ordinal-study":
        from src.ordinal_release import compare_six
        from src.ordinal_study import run_study

        run_study(args.data_dir, args.output_dir)
        print(compare_six(args.output_dir, args.five_family_selection))
    elif args.action == "tune":
        from src.tune import tune

        default_search = "xgboost_search.json" if args.model == "xgboost" else "tjepa_search.json"
        print(tune(args.data_dir, args.output_dir, args.config or configs / (args.model + ".json"),
                   args.search or configs / default_search, args.max_trials, args.budget_minutes,
                   model=args.model))
    elif args.action == "source":
        from src.package import package_source

        print(package_source(args.out))
    elif args.action == "capacity" and args.model == "xgboost":
        from src.package import package_tree_capacities
        from src.tree_capacity import train_tree_capacities

        if args.widths is not None:
            parser.error("--widths is supported only for T-JEPA")
        summary = train_tree_capacities(args.data_dir, args.output_dir, args.config)
        print(summary)
        print(package_tree_capacities(summary, summary.parent / "all_five_tree_packages.zip"))
    elif args.action == "capacity":
        from src.capacity import train_capacities

        if args.config is not None:
            parser.error("--config in the capacity command is supported only for XGBoost")
        summary = train_capacities(args.data_dir, args.output_dir, args.widths)
        print(summary)
        if args.widths is None or set(args.widths) == {16, 32, 48, 64, 96}:
            from src.package import package_capacities

            print(package_capacities(summary, summary.parent / "all_five_packages.zip"))
    elif args.action == "bundle":
        from src.package import package_capacity_collection

        print(package_capacity_collection(
            args.output_dir / "capacity" / "all_five_packages.zip",
            args.output_dir / "tree_capacity" / "all_five_tree_packages.zip",
            args.output_dir / "all_ten_model_packages.zip",
        ))
    elif args.action == "audit":
        from src.audit import audit

        print(audit(args.data_dir, args.out))
    else:
        from src.package import package_model

        print(package_model(args.model_dir, args.out))


if __name__ == "__main__":
    main()
