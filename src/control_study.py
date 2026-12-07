"""Compare supervised MLP and FT-Transformer controls with forward validation."""

import argparse
import importlib
import platform
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .control_predict import predict_frame
from .evaluate import evaluate
from .features import fit_schema, transform
from .history import GROUPS
from .inference import TIERS, submission_frame
from .models.neural_inference import encode_inputs, fit_schema as fit_neural_schema
from .train import CONFIG_DIR
from .tune import _hash_file, _json, _official_score, _read, _write, _writer_lock


TARGETS = (97141, 250053, 465429, 1265925, 1885669)
FAMILIES = {"mlp": "control_mlp", "ft_transformer": "control_ft"}
DEVELOPMENT = ("B03", "B04")
SETTINGS = {"seed": 2026, "epochs": 15, "batch_size": 256, "lr": 0.001,
            "weight_decay": 0.01, "optimizer": "AdamW", "objective": "cross_entropy"}
FEATURE_KEYS = ("feature_profile", "attr_min_df", "attr_max_terms", "history_priors")
ARTIFACTS = ("config.json", "feature_schema.json", "neural_schema.json", "weights.pt", "submission.csv")


def _item_schema(items, features, dimensions_only=False):
    schema = fit_schema(items, profile=features["feature_profile"], min_df=features["attr_min_df"],
                        max_terms=features["attr_max_terms"],
                        history_priors=features["history_priors"] and not dimensions_only)
    if dimensions_only and features["history_priors"]:
        # Reserve the same numeric columns while reading no tier values from any row.
        schema["history_priors"] = {"groups": [g for g in GROUPS if g in items], "by_batch": {}}
    return schema


def _full_dimensions(items, data_dir, features):
    # The architecture receives only counts. Values from later folds are never passed
    # to a fold's vocabulary, scaling, historical priors, training inputs or optimizer.
    unlabeled = items.drop(columns="tier", errors="ignore")
    frame = transform(unlabeled, data_dir, _item_schema(unlabeled, features, dimensions_only=True))
    schema = fit_neural_schema(frame)
    dimensions = {key: range(len(schema[key])) for key in ("numeric", "categorical", "tokens")}
    dimensions["levels"] = [range(len(levels)) for levels in schema["levels"]]
    return dimensions


def _source_context(model, data_dir):
    import torch
    from importlib import metadata

    src = Path(__file__).resolve().parent
    names = ("control_study.py", "control_predict.py", "features.py", "history.py", "inference.py",
             "evaluate.py", "models/neural_inference.py", f"models/{FAMILIES[model]}.py")
    if model == "ft_transformer":
        names += ("models/tjepa.py",)
    return {
        "model": model,
        "code_sha256": {name: _hash_file(src / name) for name in names},
        "data_sha256": {name: _hash_file(data_dir / name) for name in
                        ("train.csv", "shop_hist_monthly.csv", "category_trend.csv", "cost_matrix.csv",
                         "evaluate.py")},
        "environment": {"python": platform.python_version(), "system": platform.system(),
                        "machine": platform.machine(), "torch": str(torch.__version__),
                        **{name: metadata.version(name) for name in ("scikit-learn", "numpy", "pandas")}},
    }


def _valid(run, signature):
    try:
        receipt = _read(run / "receipt.json")
        required = set(ARTIFACTS)
        if signature["fold"] != "full":
            required.add("official_report.txt")
        if receipt["signature"] != signature or set(receipt["sha256"]) != required:
            return False
        if any(_hash_file(run / name) != digest for name, digest in receipt["sha256"].items()):
            return False
        if signature["fold"] != "full" and float(_official_score(run)) != receipt["official_score"]:
            return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _train(model, frame, schema, labels):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(SETTINGS["seed"])
    batches = torch.Generator().manual_seed(SETTINGS["seed"])
    tensors = [torch.from_numpy(v) for v in encode_inputs(frame, schema)]
    targets = torch.from_numpy(labels.astype(np.int64))
    opt = torch.optim.AdamW(model.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["weight_decay"])
    model.train()
    losses = []
    start = time.perf_counter()
    for _ in range(SETTINGS["epochs"]):
        summed_loss = 0.0
        for ix in torch.randperm(len(targets), generator=batches).split(SETTINGS["batch_size"]):
            opt.zero_grad(set_to_none=True)
            logits = model(*(v.index_select(0, ix) for v in tensors))
            loss = F.cross_entropy(logits, targets.index_select(0, ix))
            loss.backward()
            opt.step()
            summed_loss += loss.item() * len(ix)
        losses.append(summed_loss / len(targets))
    return losses, time.perf_counter() - start


def _signature(context, config, fold, data_dir):
    signature = {"context": context, "config": config, "fold": fold}
    if fold == "full":
        signature["public_sha256"] = _hash_file(data_dir / "test_public.csv")
    return signature


def _run_fold(family_dir, data_dir, items, module, config, context, fold):
    import torch

    tier = config["tier"]
    dest = family_dir / f"tier_{tier}" / fold
    # Different folds and tiers use different OS locks, including in separate worker processes.
    lock = family_dir / ".locks" / f"{tier}_{fold}"
    lock.mkdir(parents=True, exist_ok=True)
    sig = _signature(context, config, fold, data_dir)
    with _writer_lock(lock):
        if _valid(dest, sig):
            print(f"{config['model']} tier {tier} {fold}: verified cache", flush=True)
            return _read(dest / "receipt.json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        train = items if fold == "full" else items.loc[items.listing_batch < fold]
        if fold == "full":
            test = pd.read_csv(data_dir / "test_public.csv").drop(columns="tier", errors="ignore")
        else:
            truth = items.loc[items.listing_batch == fold]
            test = truth.drop(columns="tier")
        if train.empty or test.empty or train["item_id"].isin(test["item_id"]).any():
            raise ValueError(f"{fold} requires nonempty, disjoint training and prediction items")
        labels = pd.Categorical(train["tier"], categories=TIERS).codes
        if (labels < 0).any():
            raise ValueError("Unknown tier in the training table")
        with TemporaryDirectory(dir=dest.parent) as tmp:
            staged = Path(tmp) / "completed"
            staged.mkdir()
            start = time.perf_counter()
            features = _item_schema(train, config["features"])
            frame = transform(train, data_dir, features)
            schema = fit_neural_schema(frame)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SETTINGS["seed"])
                model = module.build_model(schema, config["spec"])
                losses, seconds = _train(model, frame, schema, labels)
            torch.save(model.state_dict(), staged / "weights.pt")
            for file, values in (("feature_schema", features), ("neural_schema", schema), ("config", config)):
                _write(staged / f"{file}.json", _json(values))
            valid_frame = transform(test, data_dir, features)
            predict_start = time.perf_counter()
            probabilities = predict_frame(model, valid_frame, schema)
            predict_seconds = time.perf_counter() - predict_start
            pred = staged / "submission.csv"
            submission_frame(test.item_id, probabilities).to_csv(
                pred, index=False, float_format="%.15g", lineterminator="\n"
            )
            files = list(ARTIFACTS)
            objective = None
            if fold != "full":
                evaluate(data_dir, pred, train, test, truth, staged)
                objective = float(_official_score(staged))
                files.append("official_report.txt")
            receipt = {
                "model": config["model"], "tier": tier, "fold": fold, "target_parameters": config["target_parameters"],
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "training_rows": len(train), "prediction_rows": len(test),
                "training_batches": sorted(train.listing_batch.unique().tolist()),
                "device": "cpu", "torch_threads": torch.get_num_threads(), "epoch_train_losses": losses,
                "training_wall_seconds": seconds, "prediction_wall_seconds": predict_seconds,
                "total_wall_seconds": time.perf_counter() - start, "official_score": objective,
                "signature": sig, "sha256": {f: _hash_file(staged / f) for f in files},
            }
            _write(staged / "receipt.json", _json(receipt))
            previous = Path(tmp) / "previous"
            if dest.exists():
                dest.rename(previous)
            try:
                staged.rename(dest)
            except OSError:
                if previous.exists():
                    previous.rename(dest)
                raise
        print(f"{config['model']} tier {tier} {fold}: parameters={receipt['trainable_parameters']} "
              f"score={objective} train_seconds={seconds:.2f}", flush=True)
        return receipt


def _select(family_dir, configs, context, data_dir):
    # Verify every required development artifact before replacing any prior selection.
    rows = []
    for tier, config in configs.items():
        scores = {}
        for fold in DEVELOPMENT:
            run = family_dir / f"tier_{tier}" / fold
            if not _valid(run, _signature(context, config, fold, data_dir)):
                raise ValueError(f"Missing or stale development result for {config['model']} tier {tier} {fold}")
            scores[fold] = float(_official_score(run))
        rows.append({"tier": tier, **scores, "mean": round(sum(scores.values()) / 2, 6)})
    winner = min(rows, key=lambda row: (-row["mean"], row["tier"]))
    selection = {"selected_tier": winner["tier"], "model": context["model"], "development_means": rows,
                 "rule": "Highest equal mean of official B03/B04 results, then smaller tier",
                 "selected_config": configs[winner["tier"]], "context": context}
    _write(family_dir / "selection.json", _json(selection))
    return winner["tier"]


def run_study(model, data_dir, output_dir, tiers=(1, 2, 3, 4, 5), stage="all"):
    """Run independent capacity fits, or select one from completed forward folds."""
    import torch

    if model not in FAMILIES or stage not in ("development", "selection", "full", "all"):
        raise ValueError("Unknown model or study stage")
    tiers = tuple(tiers)
    if not tiers or len(tiers) != len(set(tiers)) or any(type(t) is not int or not 1 <= t <= 5 for t in tiers):
        raise ValueError("Choose distinct tiers from 1 through 5")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data_dir, family_dir = Path(data_dir), Path(output_dir) / model
    family_dir.mkdir(parents=True, exist_ok=True)
    module = importlib.import_module(".models." + FAMILIES[model], __package__)
    base = _read(CONFIG_DIR / "tjepa_selected.json")
    feature_settings = {key: base[key] for key in FEATURE_KEYS}
    items = pd.read_csv(data_dir / "train.csv")
    if set(items.listing_batch.unique()) != {"B01", "B02", "B03", "B04", "B05"}:
        raise ValueError("Expected training batches B01 through B05")
    dims = _full_dimensions(items, data_dir, feature_settings)
    context = _source_context(model, data_dir)
    configs = {
        i: {"model": model, "tier": i, "target_parameters": n, "spec": module.choose_spec(dims, n),
            "features": feature_settings, "training": SETTINGS}
        for i, n in enumerate(TARGETS, 1)
    }
    if stage in ("development", "all"):
        for i in tiers:
            for fold in DEVELOPMENT:
                _run_fold(family_dir, data_dir, items, module, configs[i], context, fold)
    if stage in ("selection", "all"):
        with _writer_lock(family_dir):
            winner = _select(family_dir, configs, context, data_dir)
            _run_fold(family_dir, data_dir, items, module, configs[winner], context, "B05")
    if stage in ("full", "all"):
        for i in tiers:
            _run_fold(family_dir, data_dir, items, module, configs[i], context, "full")
    return family_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=tuple(FAMILIES))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/control_study"))
    parser.add_argument("--tiers", type=int, nargs="+", choices=range(1, 6), default=range(1, 6))
    parser.add_argument("--stage", choices=("development", "selection", "full", "all"), default="all")
    args = parser.parse_args()
    run_study(args.model, args.data_dir, args.output_dir, args.tiers, args.stage)


if __name__ == "__main__":
    main()
