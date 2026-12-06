"""Offline inference for the frozen feature encoder and the tabular ResNet."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


EPS = np.float32(1e-5)


def _numeric_matrix(frame, columns):
    aligned = frame.reindex(columns=columns)
    numeric = aligned.apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
    values[~np.isfinite(values)] = np.nan
    return values


def _category_strings(series):
    return series.astype("string").fillna("__missing__")


def fit_schema(frame):
    """Fit training-only category dictionaries, numeric scaling and column order."""
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Expected a nonempty training matrix with unique feature columns")

    # The feature builder assigns tok_* to training-vocabulary indicators.
    tokens = [column for column in frame if column.startswith("tok_")]
    structured = frame.drop(columns=tokens)
    categorical = list(structured.select_dtypes(include=["object", "string", "category"]))
    numeric = [column for column in structured if column not in categorical]
    levels = [sorted(_category_strings(frame[column]).unique().tolist()) for column in categorical]

    values = _numeric_matrix(frame, numeric)
    medians = np.zeros(len(numeric), dtype=np.float32)
    for index in range(len(numeric)):
        observed = values[:, index]
        observed = observed[np.isfinite(observed)]
        if observed.size:
            medians[index] = np.median(observed)
    filled = np.where(np.isnan(values), medians, values)
    return {
        "numeric": numeric,
        "categorical": categorical,
        "levels": levels,
        "tokens": tokens,
        "medians": medians.tolist(),
        "means": filled.mean(axis=0).tolist(),
        "stds": np.maximum(filled.std(axis=0), 1e-6).tolist(),
    }


def encode_inputs(frame, schema):
    """Build numeric features, missingness flags, category codes and an attribute bag."""
    if not frame.columns.is_unique:
        raise ValueError("Expected unique feature columns")

    numeric = _numeric_matrix(frame, schema["numeric"])
    missing = np.isnan(numeric)
    filled = np.where(missing, np.asarray(schema["medians"], np.float32), numeric)
    scaled = (filled - np.asarray(schema["means"], np.float32)) / np.asarray(schema["stds"], np.float32)
    scaled = np.clip(scaled, -5, 5)
    categories = frame.reindex(columns=schema["categorical"])
    codes = np.empty((len(frame), len(schema["categorical"])), dtype=np.int64)
    offset = 0
    for index, (column, levels) in enumerate(zip(schema["categorical"], schema["levels"])):
        # Each field owns an unknown code, followed by its observed category codes.
        field_codes = pd.Categorical(_category_strings(categories[column]), categories=levels).codes
        codes[:, index] = field_codes.astype(np.int64) + 1 + offset
        offset += len(levels) + 1

    flags = (_numeric_matrix(frame, schema["tokens"]) > 0).astype(np.float32)
    flags /= np.sqrt(np.maximum(1, flags.sum(axis=1, keepdims=True)))
    return scaled, missing.astype(np.float32), codes, flags


def _linear(values, weights, name):
    return values @ weights[name + ".weight"].T + weights[name + ".bias"]


def _layer_norm(values, weights, name):
    centered = values - values.mean(axis=-1, keepdims=True)
    variance = np.mean(centered * centered, axis=-1, keepdims=True)
    normalized = centered / np.sqrt(variance + EPS)
    return normalized * weights[name + ".weight"] + weights[name + ".bias"]


def _batch_norm(values, weights, name):
    centered = values - weights[name + ".running_mean"]
    normalized = centered / np.sqrt(weights[name + ".running_var"] + EPS)
    return normalized * weights[name + ".weight"] + weights[name + ".bias"]


def _softmax(logits):
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def _split_heads(tokens, num_heads):
    rows, fields, width = tokens.shape
    return tokens.reshape(rows, fields, num_heads, width // num_heads).transpose(0, 2, 1, 3)


def _contextualize(inputs, weights, config):
    numeric, missing, categories, attributes = inputs
    field_tokens = (numeric[:, :, None] * weights["encoder.num_w"] + weights["encoder.num_b"]
                    + missing[:, :, None] * weights["encoder.num_missing"])
    category_tokens = weights["encoder.embedding.weight"][categories]
    attribute_token = attributes @ weights["encoder.text_w"] + weights["encoder.text_b"]
    cls = weights["encoder.cls"]
    cls = np.broadcast_to(cls, (len(numeric), 1, cls.shape[-1]))
    tokens = np.concatenate((cls, field_tokens, category_tokens, attribute_token[:, None, :]), axis=1)
    for index in range(config["encoder_blocks"]):
        block = f"encoder.blocks.{index}"
        normalized = _layer_norm(tokens, weights, block + ".ln1")
        qkv = _linear(normalized, weights, block + ".qkv")
        query, key, value = (_split_heads(part, config["attention_heads"]) for part in np.split(qkv, 3, axis=-1))
        logits = query @ key.swapaxes(-1, -2) / np.float32(np.sqrt(query.shape[-1]))
        attended = _softmax(logits) @ value
        attended = attended.transpose(0, 2, 1, 3).reshape(tokens.shape)
        tokens = tokens + _linear(attended, weights, block + ".proj")
        normalized = _layer_norm(tokens, weights, block + ".ln2")
        activation, gate = np.split(_linear(normalized, weights, block + ".fc1"), 2, axis=-1)
        tokens = tokens + _linear(np.maximum(activation, 0) * gate, weights, block + ".fc2")
    # The ResNet takes one contextual embedding per field, excluding CLS.
    return tokens[:, 1:, :].reshape(len(numeric), -1)


def _class_probabilities(representations, weights, config):
    scaled = (representations - weights["representation_mean"]) / weights["representation_scale"]
    values = _linear(np.clip(scaled, -6, 6), weights, "head.proj")
    for index in range(config["resnet_blocks"]):
        block = f"head.blocks.{index}"
        normalized = _batch_norm(values, weights, block + ".norm")
        hidden = np.maximum(_linear(normalized, weights, block + ".fc1"), 0)
        values = values + _linear(hidden, weights, block + ".fc2")
    normalized = np.maximum(_batch_norm(values, weights, "head.outnorm"), 0)
    return _softmax(_linear(normalized, weights, "head.out"))


def predict_proba(X, model_dir):
    """Return an array of five probabilities per product in D, C, B, A, S order."""
    with np.load(Path(model_dir) / "tjepa_resnet.npz", allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        weights = {key: archive[key] for key in archive.files if key != "metadata"}
    config = metadata["config"]
    batch_size = config["inference_batch_size"]
    if batch_size < 1:
        raise ValueError("inference_batch_size must be positive")
    inputs = encode_inputs(X, metadata["schema"])
    probabilities = np.empty((len(X), 5), dtype=np.float32)
    for start in range(0, len(X), batch_size):
        batch = slice(start, start + batch_size)
        representations = _contextualize(tuple(values[batch] for values in inputs), weights, config)
        probabilities[batch] = _class_probabilities(representations, weights, config)
    return probabilities
