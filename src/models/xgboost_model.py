"""Five-tier XGBoost classifier with portable, training-fitted category codes."""

import json
import os
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xgboost as xgb


TIERS = ("D", "C", "B", "A", "S")
MODEL_FILE = "xgboost.ubj"


def _matrix(X, schema, labels=None):
    frame = X.loc[:, schema["features"]].copy()
    for column, levels in schema["categories"].items():
        # XGBoost 2.1.4 needs the same category-to-code mapping at training and inference.
        # An unseen category is missing and follows the tree's learned missing-value branch.
        frame[column] = pd.Categorical(frame[column], categories=levels)
    return xgb.DMatrix(frame, label=labels, enable_categorical=True, nthread=1)


def fit(X, y, config, model_dir):
    """Fit one multiclass booster and save its feature and category schema with it."""
    labels = pd.Series(np.asarray(y))
    if not pd.api.types.is_numeric_dtype(labels):
        labels = labels.map(dict(zip(TIERS, range(len(TIERS)))))
    if len(labels) != len(X) or not labels.isin(range(len(TIERS))).all():
        raise ValueError("Expected one tier in D,C,B,A,S (or 0 through 4) for each training row")
    categories = X.select_dtypes(include=["object", "string", "category"]).columns
    schema = {
        "features": X.columns.tolist(),
        "categories": {col: sorted(X[col].dropna().unique().tolist()) for col in categories},
    }
    params = dict(config["params"])
    params.update(objective="multi:softprob", num_class=len(TIERS), nthread=1, device="cpu")
    model = xgb.train(
        params, _matrix(X, schema, labels.to_numpy(dtype=np.int32)),
        num_boost_round=config["num_boost_round"],
    )
    model.set_attr(input_schema=json.dumps(schema, ensure_ascii=False))
    dest = Path(model_dir)
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp) / MODEL_FILE
        model.save_model(path)
        path.replace(dest / MODEL_FILE)


def predict_proba(X, model_dir):
    """Return a matrix of probabilities in D, C, B, A, S order."""
    model = xgb.Booster(params={"nthread": 1, "device": "cpu"})
    model.load_model(Path(model_dir) / MODEL_FILE)
    schema = json.loads(model.attr("input_schema"))
    return model.predict(_matrix(X, schema))


def save_prefixes(model_dir, outputs_by_round):
    """Export complete boosting rounds to distinct directories and return their tree counts.

    Each key is a positive number of boosting rounds, each value a destination
    directory. The original booster and existing destination assets are preserved.
    """
    source = (Path(model_dir) / MODEL_FILE).resolve(strict=True)
    model = xgb.Booster(model_file=source)
    rounds = model.num_boosted_rounds()
    if not model.attr("input_schema"):
        raise ValueError("Source booster is missing its training feature schema")
    if not outputs_by_round:
        raise ValueError("Provide at least one boosting round to export")

    targets = {}
    for count, folder in outputs_by_round.items():
        if type(count) is not int or not 1 <= count <= rounds:
            raise ValueError(f"Expected an integer between 1 and {rounds} boosting rounds, got {count}")
        dest = Path(folder).resolve() / MODEL_FILE
        if dest == source or dest in targets.values():
            raise ValueError("Prefix destinations must be distinct from each other and the source booster")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        targets[count] = dest

    nodes = model.trees_to_dataframe()
    leaves = nodes["Yes"].isna().groupby(nodes["Tree"], sort=True).sum()
    if len(leaves) != rounds * len(TIERS):
        raise ValueError("Expected one tree per tier in each boosting round")
    leaf_counts = leaves.cumsum()
    node_counts = nodes.groupby("Tree", sort=True).size().cumsum()
    stats = {}
    with ExitStack() as stack:
        staged = {}
        for count, dest in targets.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(stack.enter_context(TemporaryDirectory(dir=dest.parent))) / MODEL_FILE
            if count == rounds:
                shutil.copyfile(source, tmp)
            else:
                # Native slicing operates on boosting rounds, preserving all five classes
                # and the training schema, categorical feature types and category codes.
                model[:count].save_model(tmp)
            staged[dest] = tmp
            tree_count = count * len(TIERS)
            leaf_count = int(leaf_counts.iloc[tree_count - 1])
            stats[count] = {
                "num_boost_round": count,
                "tree_count": tree_count,
                "leaf_count": leaf_count,
                "split_count": int(node_counts.iloc[tree_count - 1]) - leaf_count,
            }

        published = []
        try:
            for dest, tmp in staged.items():
                # Both paths share a filesystem. A concurrent writer wins without overwrite.
                os.link(tmp, dest)
                published.append(dest)
        except OSError:
            for dest in published:
                if dest.exists() and dest.samefile(staged[dest]):
                    dest.unlink()
            raise
    return stats
