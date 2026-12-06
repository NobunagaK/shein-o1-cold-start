"""Five-tier XGBoost classifier with portable, training-fitted category codes."""

import json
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
