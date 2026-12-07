"""Inference for the supervised MLP and FT-Transformer research controls."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from .features import transform
from .inference import submission_frame
from .models.neural_inference import encode_inputs


def predict_frame(model, X, neural_schema, batch_size=256):
    """Return D, C, B, A, S probabilities in input order using the model's device."""
    model.eval()
    device = next(model.parameters()).device
    values = [torch.from_numpy(array) for array in encode_inputs(X, neural_schema)]
    result = np.empty((len(X), 5), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            rows = slice(start, start + batch_size)
            batch = [tensor[rows].to(device) for tensor in values]
            result[rows] = model(*batch).softmax(dim=1).cpu().numpy()
    return result


def predict_file(model_dir, data_dir, out):
    """Run one full-data research checkpoint on CPU and write the competition CSV."""
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if config["model"] == "mlp":
        from .models.control_mlp import build_model
    elif config["model"] == "ft_transformer":
        from .models.control_ft import build_model
    else:
        raise ValueError(f"Unknown research model: {config['model']!r}")
    feature_schema = json.loads((model_dir / "feature_schema.json").read_text(encoding="utf-8"))
    neural_schema = json.loads((model_dir / "neural_schema.json").read_text(encoding="utf-8"))
    # These CPU controls were fitted and scored with one intra-op thread.
    torch.set_num_threads(1)
    model = build_model(neural_schema, config["spec"])
    state = torch.load(model_dir / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    data_dir = Path(data_dir)
    table = data_dir / "test.csv"
    if not table.is_file():
        table = data_dir / "test_public.csv"
    items = pd.read_csv(table)
    X = transform(items, data_dir, feature_schema)
    predictions = submission_frame(items["item_id"], predict_frame(model, X, neural_schema))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        staged = Path(temporary) / "pred.csv"
        predictions.to_csv(staged, index=False, float_format="%.15g", lineterminator="\n")
        staged.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    predict_file(args.model_dir, args.data_dir, args.out)


if __name__ == "__main__":
    main()
