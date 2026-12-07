"""A supervised MLP with categorical embeddings and two equal-width hidden layers."""

from math import isqrt

import torch
from torch import nn


def choose_spec(full_schema, target):
    """Choose the nearest hidden width using the full input schema and a parameter budget."""
    if type(target) is not int or target < 1:
        raise ValueError("target must be a positive integer parameter count")
    embedding_dim = 16
    n_codes = sum(len(levels) + 1 for levels in full_schema["levels"])
    n_inputs = (2 * len(full_schema["numeric"]) + len(full_schema["tokens"])
                + len(full_schema["categorical"]) * embedding_dim)

    # For hidden width h, the embedding and the three affine layers contain
    # n_codes*d + (n_inputs+1)*h + (h+1)*h + (h+1)*5 parameters.
    constant = n_codes * embedding_dim + 5
    linear = n_inputs + 7
    root = max(1, (isqrt(linear * linear + 4 * max(0, target - constant)) - linear) // 2)
    width = min((root, root + 1), key=lambda h: abs(constant + linear * h + h * h - target))
    return {"embedding_dim": embedding_dim, "hidden_width": width, "dropout": 0.1}


class ControlMLP(nn.Module):
    """Predict five tier logits from the same four input arrays as the T-JEPA encoder."""

    def __init__(self, schema, spec):
        super().__init__()
        dim = spec["embedding_dim"]
        width = spec["hidden_width"]
        n_codes = sum(len(levels) + 1 for levels in schema["levels"])
        self.embedding = nn.Embedding(n_codes, dim)
        n_inputs = 2 * len(schema["numeric"]) + len(schema["tokens"]) + len(schema["categorical"]) * dim
        self.layers = nn.Sequential(
            nn.Linear(n_inputs, width),
            nn.ReLU(),
            nn.Dropout(spec["dropout"]),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Dropout(spec["dropout"]),
            nn.Linear(width, 5),
        )

    def forward(self, numeric, missing=None, categories=None, attributes=None):
        if missing is None:
            numeric, missing, categories, attributes = numeric
        embedded = self.embedding(categories).flatten(start_dim=1)
        return self.layers(torch.cat((numeric, missing, embedded, attributes), dim=1))


def build_model(schema, spec):
    """Build the fixed architecture for a fold-specific vocabulary."""
    return ControlMLP(schema, spec)
