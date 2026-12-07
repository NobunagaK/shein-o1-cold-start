"""Reproduce the retrospective B05 comparison using the 20 fixed configurations."""

import csv
import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .capacity import SIZES
from .evaluate import evaluate
from .features import transform
from .inference import submission_frame
from .train import CONFIG_DIR, train_model
from .tree_capacity import ROUNDS
from .tune import _candidates, _json, _official_score, _read, _write


def _fit_native(model, config, data_dir, folder):
    folder.mkdir(parents=True)
    with TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        request = work / "config.json"
        request.write_text(_json(config), encoding="utf-8")
        model_dir = train_model(model, data_dir, work, request, val_batch="B05")
        fold = folder / "B05"
        model_dir.parent.rename(fold)
    return fold


def _tree_folds(data_dir, output, items):
    import xgboost as xgb
    from .models.xgboost_model import _matrix

    config = _read(CONFIG_DIR / "xgboost_selected.json")
    rounds = ROUNDS[-1]
    run = _fit_native("xgboost", dict(config, num_boost_round=rounds), data_dir, output / f"round_{rounds}")
    model = run / "model"
    booster = xgb.Booster(params={"nthread": 1, "device": "cpu"}, model_file=model / "xgboost.ubj")
    if booster.num_boosted_rounds() != rounds:
        raise ValueError(f"Expected {rounds} trained boosting rounds")
    train = items.loc[items.listing_batch < "B05"]
    truth = items.loc[items.listing_batch == "B05"]
    test = truth.drop(columns="tier")
    features = transform(test, data_dir, _read(model / "features.json"))
    matrix = _matrix(features, json.loads(booster.attr("input_schema")))
    for count in ROUNDS[:-1]:
        fold = output / f"round_{count}" / "B05"
        fold.mkdir(parents=True)
        _write(fold / "config.json", _json(dict(config, num_boost_round=count)))
        prediction = fold / "predictions.csv"
        probabilities = booster.predict(matrix, iteration_range=(0, count))
        submission_frame(test.item_id, probabilities).to_csv(
            prediction, index=False, float_format="%.15g", lineterminator="\n"
        )
        evaluate(data_dir, prediction, train, test, truth, fold)
        yield f"round_{count}", fold
    yield f"round_{rounds}", run


def _tjepa_folds(data_dir, output):
    base = _read(CONFIG_DIR / "tjepa_resnet.json")
    configs = dict(_candidates(base, CONFIG_DIR / "tjepa_search_gpu.json", None, "tjepa_resnet"))
    for width, name in SIZES.items():
        label = f"width_{width}"
        yield label, _fit_native("tjepa_resnet", configs[name], data_dir, output / label)


def _control_folds(model, data_dir, output, items):
    import torch
    from . import control_study

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    module = importlib.import_module(".models." + control_study.FAMILIES[model], __package__)
    context = control_study._source_context(model, data_dir)
    base = _read(CONFIG_DIR / "tjepa_selected.json")
    features = {key: base[key] for key in control_study.FEATURE_KEYS}
    specs = _read(CONFIG_DIR / "b05_control_specs.json")[model]
    if len(specs) != len(control_study.TARGETS):
        raise ValueError(f"Expected one frozen {model} architecture for every parameter budget")
    for tier, (target, spec) in enumerate(zip(control_study.TARGETS, specs), 1):
        config = {"model": model, "tier": tier, "target_parameters": target, "spec": spec,
                  "features": features, "training": control_study.SETTINGS}
        control_study._run_fold(output, data_dir, items, module, config, context, "B05")
        label = f"tier_{tier}"
        yield label, output / label / "B05"


def review_b05(data_dir, output_dir):
    """Run B01–B04 fits against B05 and return a summary in a new output directory."""
    data_dir, output = Path(data_dir), Path(output_dir)
    items = pd.read_csv(data_dir / "train.csv")
    if set(items.listing_batch) != {"B01", "B02", "B03", "B04", "B05"} or not items.item_id.is_unique:
        raise ValueError("Expected distinct training items from B01 through B05")
    output.mkdir(parents=True, exist_ok=False)
    families = {
        "xgboost": _tree_folds(data_dir, output / "xgboost", items),
        "tjepa_resnet": _tjepa_folds(data_dir, output / "tjepa_resnet"),
        **{model: _control_folds(model, data_dir, output / model, items) for model in ("mlp", "ft_transformer")},
    }
    rows = []
    for model, folds in families.items():
        for capacity, fold in folds:
            report = (fold / "official_report.txt").relative_to(output)
            rows.append((model, capacity, str(_official_score(fold)), report.as_posix()))
    summary = output / "summary.csv"
    with summary.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "capacity", "b05_objective", "official_report"))
        writer.writerows(rows)
    return summary
