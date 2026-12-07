"""Train one candidate and optionally evaluate a strictly later listing batch."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .data import load_split
from .evaluate import evaluate
from .features import fit_schema, transform
from .inference import TIERS, write_predictions


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def train_model(model, data_dir, output_dir, config_path=None, val_batch=None):
    config_path = config_path or CONFIG_DIR / (model + ".json")
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if model == "xgboost":
        from .models.xgboost_model import fit
    elif model == "tjepa_resnet":
        from .models.tjepa import fit
    else:
        raise ValueError(f"Unknown model: {model!r}")
    data_dir = Path(data_dir)
    train, items = load_split(data_dir, val_batch)
    schema = fit_schema(
        train, profile=config.get("feature_profile", "base"), min_df=config.get("attr_min_df", 25),
        max_terms=config.get("attr_max_terms", 140), history_priors=config.get("history_priors", False),
    )
    features = transform(train, data_dir, schema)
    y = pd.Categorical(train["tier"], categories=TIERS).codes
    if (y < 0).any():
        raise ValueError("The training table contains unknown tiers.")

    run = Path(output_dir) / model / (val_batch or "full")
    run.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run.parent) as tmp:
        staged = Path(tmp) / "new"
        model_dir = staged / "model"
        model_dir.mkdir(parents=True)
        if model == "tjepa_resnet":
            metrics = {}
            fit(features, y, config, model_dir, metrics=metrics)
            (staged / "training_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        else:
            fit(features, y, config, model_dir)
        (model_dir / "features.json").write_text(json.dumps(schema, ensure_ascii=False), encoding="utf-8")
        (model_dir / "manifest.json").write_text(json.dumps({"model": model}), encoding="utf-8")
        (staged / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        if val_batch:
            prediction = staged / "predictions.csv"
            write_predictions(items, data_dir, model_dir, prediction)
            truth = pd.read_csv(data_dir / "train.csv", usecols=["listing_batch", "item_id", "tier"])
            report = evaluate(data_dir, prediction, train, items, truth[truth.listing_batch == val_batch], staged)
            print(report, end="")

        # Preserve the preceding successful run if a fit or evaluation fails.
        previous = Path(tmp) / "previous"
        if run.exists():
            run.rename(previous)
        try:
            staged.rename(run)
        except OSError:
            if previous.exists() and not run.exists():
                previous.rename(run)
            raise
    return run / "model"
