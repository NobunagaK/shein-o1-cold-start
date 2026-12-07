"""Compare the same five encoder sizes with six or zero JEPA pretraining epochs."""

import csv
import hashlib
import io
from decimal import Decimal
from pathlib import Path

import pandas as pd

from .capacity import ASSETS, SIZES
from .inference import write_predictions
from .train import CONFIG_DIR, train_model
from .tree_capacity import ROUNDS
from .tune import (_cache_valid, _candidates, _context, _hash_file, _json, _read,
                   _run_fold, _write, _writer_lock)


MODEL = "tjepa_resnet"
FOLDS = ("B03", "B04", "B05")
FAMILY_ORDER = ("xgboost", "no_pretrain", MODEL, "mlp", "ft_transformer")
CAPACITIES = {"xgboost": ROUNDS, "mlp": range(1, 6), "ft_transformer": range(1, 6),
              MODEL: tuple(SIZES), "no_pretrain": tuple(SIZES)}


def paired_configs():
    base = _read(CONFIG_DIR / "tjepa_resnet.json")
    candidates = dict(_candidates(base, CONFIG_DIR / "tjepa_search_gpu.json", None, MODEL))
    original = {width: candidates[name] for width, name in SIZES.items()}
    return {MODEL: original, "no_pretrain": {w: dict(cfg, pretrain_epochs=0) for w, cfg in original.items()}}


def _development_winners(scores):
    winners = []
    for family in FAMILY_ORDER:
        rows = scores[family]
        if sorted(row["capacity"] for row in rows) != list(CAPACITIES[family]):
            raise ValueError(f"Expected five distinct capacities for {family}")
        def dev(row):
            return (Decimal(str(row["B03"])) + Decimal(str(row["B04"]))) / 2
        best = min(rows, key=lambda row: (-dev(row), row["capacity"]))
        winners.append({"family": family, **{k: best[k] for k in ("capacity", "B03", "B04")},
                        "development_mean": format(dev(best), ".5f")})
    return winners


def select_families(scores):
    """Select capacity on B03/B04; consult B05 only for the five family winners."""
    finalists = _development_winners(scores)
    for row in finalists:
        row["B05"] = next(r["B05"] for r in scores[row["family"]] if r["capacity"] == row["capacity"])
    # min is stable, so the published family order is used only for a two-score tie.
    winner = min(finalists, key=lambda r: (-Decimal(str(r["B05"])), -Decimal(r["development_mean"])))
    return {"selected_family": winner["family"], "selected_capacity": winner["capacity"], "finalists": finalists,
            "family_tie_order": list(FAMILY_ORDER)}


def _full_model(data_dir, trial, items):
    full = trial / MODEL / "full"
    assets = (*ASSETS, "submission_public.csv")
    if not _cache_valid(full, assets):
        model = train_model(MODEL, data_dir, trial, trial / "config.json")
        write_predictions(items, data_dir, model, full / "submission_public.csv")
        _write(full / "checksums.json", _json({name: _hash_file(full / name) for name in assets}))
    return full / "model"


def run_study(data_dir, output_dir):
    """Fit 10 fixed recipes on B03/B04/B05 and all labeled data; write the selection."""
    data_dir, out = Path(data_dir), Path(output_dir)
    references = _read(CONFIG_DIR / "pretraining_references.json")
    configs = paired_configs()
    context = _context(data_dir, _read(CONFIG_DIR / "tjepa_resnet.json"), MODEL)
    if context["inputs"] != references["official_inputs_sha256"]:
        raise ValueError("Historical reference scores require the matching official training tables and scorer")
    context.update(configs=configs, public_sha256=_hash_file(data_dir / "test_public.csv"),
                   study_sha256=_hash_file(Path(__file__)), references_sha256=_hash_file(CONFIG_DIR / "pretraining_references.json"))
    fingerprint = hashlib.sha256(_json(context).encode("utf-8")).hexdigest()
    root = out / "runs" / fingerprint
    root.mkdir(parents=True, exist_ok=True)
    public = pd.read_csv(data_dir / "test_public.csv").drop(columns="tier", errors="ignore")
    scores = dict(references["scores"])
    models = {}
    with _writer_lock(out):
        _write(root / "context.json", _json(context))
        for family, settings in configs.items():
            scores[family] = []
            for width, config in settings.items():
                trial = root / family / f"width_{width}"
                trial.mkdir(parents=True, exist_ok=True)
                _write(trial / "config.json", _json(config))
                row = {"capacity": width, **{fold: str(_run_fold(data_dir, trial, fold, None, MODEL)) for fold in FOLDS[:2]}}
                scores[family].append(row)
        _write(root / "development_selection.json", _json(_development_winners(scores)))
        for family in configs:
            for row in scores[family]:
                width = row["capacity"]
                trial = root / family / f"width_{width}"
                row["B05"] = str(_run_fold(data_dir, trial, "B05", None, MODEL))
                models[family, width] = _full_model(data_dir, trial, public)
        selection = select_families(scores)
        family, capacity = selection["selected_family"], selection["selected_capacity"]
        # On the frozen external references the XGBoost finalist outranks both supervised controls.
        if family == "xgboost":
            selected = dict(_read(CONFIG_DIR / "xgboost_selected.json"), num_boost_round=capacity)
            selection["model"] = "xgboost"
        else:
            selected = configs[family][capacity]
            selection["model"] = MODEL
            selection["full_model_dir"] = models[family, capacity].relative_to(out).as_posix()
        summary = io.StringIO()
        writer = csv.DictWriter(summary, fieldnames=("family", "capacity", *FOLDS))
        writer.writeheader()
        for family in FAMILY_ORDER:
            writer.writerows(dict(family=family, **row) for row in scores[family])
        selection["run"] = root.relative_to(out).as_posix()
        selection["selected_config"] = selected
        _write(out / "summary.csv", summary.getvalue())
        _write(out / "selected_config.json", _json(selected))
        _write(out / "selection.json", _json(selection))
    return out / "selection.json"
