"""Run a trained model on listing-time features and write the competition CSV."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .features import transform


TIERS = ("D", "C", "B", "A", "S")


def submission_frame(item_ids, probabilities):
    ids = pd.Index(item_ids)
    if ids.hasnans or not ids.is_unique:
        raise ValueError("Item IDs must be unique and nonmissing.")
    p = np.asarray(probabilities, dtype=np.float64)
    if (p.shape != (len(ids), len(TIERS)) or not np.isfinite(p).all()
            or (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-6)):
        raise ValueError("Expected five finite probabilities summing to one for each item.")
    score = np.clip(p @ np.array([0, 1, 3, 7, 15]) / 15, 0, 1)
    allow = 12 * p[:, 4] + 8 * p[:, 3] >= 3 * p[:, 1] + 4 * p[:, 0]
    return pd.DataFrame({"item_id": ids, "score": score, "decision": np.where(allow, "放行", "驳回")})


def predict_frame(items, data_dir, model_dir):
    model_dir = Path(model_dir)
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    schema = json.loads((model_dir / "features.json").read_text(encoding="utf-8"))
    if manifest["model"] == "xgboost":
        from .models.xgboost_model import predict_proba
    elif manifest["model"] == "tjepa_resnet":
        from .models.neural_inference import predict_proba
    else:
        raise ValueError(f"Unknown model: {manifest['model']!r}")
    features = transform(items, data_dir, schema)
    return submission_frame(items["item_id"], predict_proba(features, model_dir))


def write_predictions(items, data_dir, model_dir, out):
    result = predict_frame(items, data_dir, model_dir)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        result.to_csv(temporary_path, index=False, encoding="utf-8", float_format="%.15g", lineterminator="\n")
        temporary_path.replace(out)
    finally:
        temporary_path.unlink(missing_ok=True)


def predict_file(data_dir, model_dir, out):
    data_dir = Path(data_dir)
    items = data_dir / "test.csv"
    if not items.is_file():
        items = data_dir / "test_public.csv"
    write_predictions(pd.read_csv(items), data_dir, model_dir, out)
