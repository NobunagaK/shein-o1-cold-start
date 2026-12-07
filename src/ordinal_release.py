"""Reproduce the selected ordinal model and compare six development-locked finalists."""

from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from .train import CONFIG_DIR
from .tune import _json, _read, _write


MODEL = "ordinal_lightgbm"


def fit_selected(data_dir, output_dir, config_path=None, val_batch=None):
    from .ordinal_study import ROUNDS, run_fold
    from .models.ordinal_model import PARAMS

    cfg = _read(config_path or CONFIG_DIR / "final_selected.json")
    rounds = cfg["num_boost_round"]
    if (cfg["model"] != MODEL or type(rounds) is not int or rounds not in ROUNDS or cfg["params"] != PARAMS
            or cfg["thresholds"] != ["C", "B", "A", "S"] or cfg["num_thresholds"] != 4
            or cfg["min_df"] != 25 or cfg["max_attribute_terms"] != 140 or cfg["history_priors"] is not False):
        raise ValueError("Expected a fixed capacity from the ordinal LightGBM study")
    fold = val_batch or "full"
    dest = Path(output_dir) / MODEL / fold
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)
        run_fold(Path(data_dir), work, fold, round_counts=(rounds,))
        generated = work / f"round_{rounds}" / fold
        if _read(generated / "config.json") != cfg:
            raise ValueError("Generated ordinal configuration differs from the requested one")
        previous = work / "previous"
        if dest.exists():
            dest.rename(previous)
        try:
            generated.rename(dest)
        except OSError:
            if previous.exists():
                previous.rename(dest)
            raise
    return dest / "model"


def compare_six(study_dir, five_family_path=None):
    """Record the development-locked comparison, then apply the explicit B05 release choice."""
    root = Path(study_dir)
    previous = _read(five_family_path or CONFIG_DIR / "five_family_selection.json")
    reference = _read(CONFIG_DIR / "pretraining_references.json")["official_inputs_sha256"]
    actual = _read(root / "environment.json")["data_sha256"]
    if any(actual.get(k) != value for k, value in reference.items() if k != "cost_matrix.csv"):
        raise ValueError("The six-family comparison requires the same official training data and scorer")
    locked = _read(root / "selection.json")
    rounds = locked["selected_rounds"]
    row = locked["winner"]
    if row["rounds"] != rounds or locked["B05_used_to_select_rounds"] is not False:
        raise ValueError("Expected a capacity locked on B03 and B04")
    fold = root / f"round_{rounds}" / "B05"
    ordinal = {"family": MODEL, "capacity": rounds, "B03": row["B03"], "B04": row["B04"],
               "development_mean": row["development_mean"], "B05": _read(fold / "receipt.json")["scores"]["objective"]}
    finalists = [*previous["finalists"], ordinal]
    priority = [*previous["family_tie_order"], MODEL]
    winner = min(finalists, key=lambda r: (-Decimal(str(r["B05"])), -Decimal(str(r["development_mean"])),
                                          priority.index(r["family"])))
    selection = {"selected_family": winner["family"], "selected_capacity": winner["capacity"],
                 "finalists": finalists, "family_tie_order": priority}
    if winner["family"] == MODEL:
        full = root / f"round_{rounds}" / "full"
        cfg = _read(full / "config.json")
        selection.update(model=MODEL, full_model_dir=(full / "model").relative_to(root).as_posix())
    else:
        cfg = previous["selected_config"]
        selection["model"] = previous["model"]
    selection["selected_config"] = cfg
    _write(root / "six_family_development_selection.json", _json(selection))

    # Keep the four-hundred-round development result above intact. The release capacity
    # was specified separately after the five B05 results were available.
    release_config = _read(CONFIG_DIR / "final_selected.json")
    release_rounds = release_config["num_boost_round"]
    posthoc = []
    for candidate in locked["candidates"]:
        n = candidate["rounds"]
        fold = root / f"round_{n}" / "B05"
        posthoc.append({"family": MODEL, "capacity": n, "B03": candidate["B03"], "B04": candidate["B04"],
                        "development_mean": candidate["development_mean"],
                        "B05": _read(fold / "receipt.json")["scores"]["objective"]})
    chosen = next(r for r in posthoc if r["capacity"] == release_rounds)
    full = root / f"round_{release_rounds}" / "full"
    cfg = _read(full / "config.json")
    if cfg != release_config:
        raise ValueError("The full ordinal model does not match the specified release recipe")
    selection.update(selected_family=MODEL, selected_capacity=release_rounds, model=MODEL, selected_config=cfg,
                     full_model_dir=(full / "model").relative_to(root).as_posix(), selected_metrics=chosen,
                     selection_basis="explicit_posthoc_B05_choice", B05_used_to_select_final_capacity=True,
                     development_selected_rounds=rounds, development_locked_winner=winner,
                     finalist_scope="Six family capacities selected on B03/B04",
                     ordinal_b05_comparison=posthoc)
    _write(root / "selected_config.json", _json(cfg))
    _write(root / "six_family_selection.json", _json(selection))
    return root / "six_family_selection.json"
