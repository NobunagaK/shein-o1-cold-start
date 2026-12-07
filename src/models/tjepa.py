"""Pretrain a feature encoder, fit a ResNet readout, and optionally fine-tune both."""
from __future__ import annotations

import copy
import json
import math
import os
import platform
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .neural_inference import encode_inputs, fit_schema
from .tabular_resnet import fit_head


class FeatureAttentionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, 4 * width)
        self.fc2 = nn.Linear(2 * width, width)

    def forward(self, features):
        batch, fields, width = features.shape
        qkv = self.qkv(self.ln1(features))
        query, key, value = (
            tensor.reshape(batch, fields, self.heads, width // self.heads).transpose(1, 2)
            for tensor in qkv.chunk(3, dim=-1)
        )
        attention = (query @ key.transpose(-1, -2) / math.sqrt(query.size(-1))).softmax(dim=-1)
        attended = (attention @ value).transpose(1, 2).reshape(batch, fields, width)
        features = features + self.proj(attended)
        activation, gate = self.fc1(self.ln2(features)).chunk(2, dim=-1)
        return features + self.fc2(F.relu(activation) * gate)


class FeatureEncoder(nn.Module):
    def __init__(self, schema, config):
        super().__init__()
        width = config["embedding_dim"]
        num_numeric = len(schema["numeric"])
        category_vocab_size = sum(len(levels) + 1 for levels in schema["levels"])
        self.num_w = nn.Parameter(torch.empty(num_numeric, width))
        self.num_b = nn.Parameter(torch.empty(num_numeric, width))
        self.num_missing = nn.Parameter(torch.empty(num_numeric, width))
        self.embedding = nn.Embedding(category_vocab_size, width)
        self.text_w = nn.Parameter(torch.empty(len(schema["tokens"]), width))
        self.text_b = nn.Parameter(torch.zeros(width))
        self.cls = nn.Parameter(torch.empty(1, 1, width))

        bound = 1 / math.sqrt(width)
        for weights in (self.num_w, self.num_b, self.num_missing, self.embedding.weight,
                        self.text_w, self.cls):
            nn.init.uniform_(weights, -bound, bound)

        self.blocks = nn.ModuleList([
            FeatureAttentionBlock(width, config["attention_heads"])
            for _ in range(config["encoder_blocks"])
        ])

    def forward(self, inputs, visible=None):
        numeric, missing, categories, attributes = inputs
        numeric_tokens = (numeric.unsqueeze(-1) * self.num_w + self.num_b
                          + missing.unsqueeze(-1) * self.num_missing)
        attribute_token = (attributes @ self.text_w + self.text_b).unsqueeze(1)
        fields = torch.cat((numeric_tokens, self.embedding(categories), attribute_token), dim=1)
        if visible is not None:
            fields = fields.index_select(1, visible)
        features = torch.cat((self.cls.expand(len(fields), -1, -1), fields), dim=1)
        for block in self.blocks:
            features = block(features)
        return features


class MaskedFieldPredictor(nn.Module):
    def __init__(self, num_fields, width, heads):
        super().__init__()
        self.field_id = nn.Embedding(num_fields, width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, context, masked):
        query = self.field_id(masked).expand(len(context), -1, -1)
        retrieved, _ = self.attention(query, context, context, need_weights=False)
        return self.output(self.norm(query + retrieved))


def _mask_groups(field_names):
    # Mask attributes together with their presence indicators so one cannot answer for the other.
    correlated = (
        ("price", "has_price_ref", "log_price", "log_price_vs_category"),
        ("n_attr_rows", "n_attr_types", "attr_value_count", "fulfillment_mode", "__attribute_terms__"),
        ("cum_sku", "log_cum_sku", "gmv_band", "hit_rate_band"),
        tuple(name for name in field_names if name.startswith("prior_")),
    )
    groups = []
    used = set()
    for names in correlated:
        group = [field_names.index(name) for name in names if name in field_names]
        if group:
            groups.append(group)
            used.update(group)
    groups.extend([index] for index in range(len(field_names)) if index not in used)
    return groups


def _sample_mask(groups, num_fields, requested, rng, device):
    masked = []
    for index in torch.randperm(len(groups), generator=rng).tolist():
        group = groups[index]
        if len(masked) + len(group) >= num_fields:
            continue  # Keep at least one contextual field.
        masked.extend(group)
        if len(masked) >= requested:
            break
    if not masked:
        # Small feature subsets may consist of only one of the correlated groups.
        masked = torch.randperm(num_fields, generator=rng)[:min(requested, num_fields - 1)].tolist()
    masked_set = set(masked)
    visible = [i for i in range(num_fields) if i not in masked_set]
    return (torch.tensor(visible, dtype=torch.long, device=device),
            torch.tensor(sorted(masked), dtype=torch.long, device=device))


def _pretrain(encoder, inputs, schema, config, device):
    fields = schema["numeric"] + schema["categorical"] + ["__attribute_terms__"]
    if len(fields) < 2:
        raise ValueError("Masked field prediction requires at least two feature fields.")
    groups = _mask_groups(fields)
    teacher = copy.deepcopy(encoder).eval().requires_grad_(False)
    predictor = MaskedFieldPredictor(len(fields), config["embedding_dim"], config["attention_heads"]).to(device)
    optimizer = torch.optim.AdamW(
        [*encoder.parameters(), *predictor.parameters()],
        lr=config["pretrain_lr"], weight_decay=config["weight_decay"],
    )
    mask_rng = torch.Generator().manual_seed(config["seed"] + 1901)
    row_rng = torch.Generator().manual_seed(config["seed"] + 1902)
    decay = config["ema_decay"]

    encoder.train()
    for _ in range(config["pretrain_epochs"]):
        order = torch.randperm(len(inputs[0]), generator=row_rng)
        for rows in order.split(config["pretrain_batch_size"]):
            rows = rows.to(device)
            batch_inputs = [values.index_select(0, rows) for values in inputs]
            visible, masked = _sample_mask(groups, len(fields), config["mask_fields"], mask_rng, device)
            context = encoder(batch_inputs, visible)
            with torch.no_grad():
                full_fields = teacher(batch_inputs)[:, 1:]
                targets = F.layer_norm(full_fields.index_select(1, masked), (config["embedding_dim"],))
                targets = targets - targets.mean(dim=0, keepdim=True)
            estimates = predictor(context, masked)
            std = torch.sqrt(context[:, 0, :].var(dim=0, unbiased=False) + 1e-4)
            loss = F.mse_loss(estimates, targets) + config["variance_weight"] * F.relu(0.5 - std).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for target, source in zip(teacher.parameters(), encoder.parameters()):
                    target.mul_(decay).add_(source, alpha=1 - decay)


def _fine_tune(encoder, head, inputs, labels, mean, scale, settings, device):
    """Adapt the pretrained encoder and the fitted classifier to the same training fold."""
    encoder.train().requires_grad_(True)
    head.train()
    optimizer = torch.optim.AdamW(
        [*encoder.parameters(), *head.parameters()],
        lr=settings["finetune_lr"], weight_decay=settings["weight_decay"],
    )
    targets = torch.tensor(labels, dtype=torch.long, device=device)
    center = torch.as_tensor(mean, device=device)
    spread = torch.as_tensor(scale, device=device)
    shuffle = torch.Generator().manual_seed(settings["seed"] + 3001)
    norms = [module for module in head.modules() if isinstance(module, nn.BatchNorm1d)]
    for _ in range(settings["finetune_epochs"]):
        order = torch.randperm(len(targets), generator=shuffle)
        for batch in order.split(settings["resnet_batch_size"]):
            for norm in norms:
                norm.train(len(batch) > 1)
            rows = batch.to(device)
            fields = encoder([values.index_select(0, rows) for values in inputs])[:, 1:, :]
            features = torch.clamp((fields.flatten(1) - center) / spread, -6, 6)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(head(features), targets[rows]).backward()
            optimizer.step()
    encoder.eval()
    head.eval()


def _training_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Use device 'auto', 'cpu', or 'cuda' (optionally 'cuda:N').")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable. Set device to 'cpu' or 'auto'.")
    return device


def fit(X, y, config, model_dir, *, metrics=None):
    """Train the encoder and head, optionally recording resources in the supplied dictionary."""
    defaults = Path(__file__).resolve().parents[2] / "configs" / "tjepa_resnet.json"
    settings = json.loads(defaults.read_text(encoding="utf-8"))
    settings.update(config)
    labels = np.asarray(y)
    if labels.shape != (len(X),) or len(X) == 0 or not np.isin(labels, np.arange(5)).all():
        raise ValueError("Expected nonempty training data with one tier index (D=0 through S=4) per row.")
    if type(settings["pretrain_epochs"]) is not int or settings["pretrain_epochs"] < 0:
        raise ValueError("pretrain_epochs must be nonnegative")
    positive = ("embedding_dim", "attention_heads", "encoder_blocks",
                "pretrain_batch_size", "mask_fields", "pretrain_threads", "resnet_width",
                "resnet_hidden", "resnet_blocks", "resnet_epochs", "resnet_batch_size",
                "resnet_threads", "inference_batch_size")
    if any(not isinstance(settings[k], int) or settings[k] < 1 for k in positive):
        raise ValueError("Model dimensions, epochs, batch sizes, masks and thread counts must be positive integers.")
    if settings["embedding_dim"] % settings["attention_heads"]:
        raise ValueError("embedding_dim must be divisible by attention_heads.")
    if not 0 < settings["ema_decay"] < 1 or not 0 <= settings["resnet_dropout"] < 1:
        raise ValueError("Expected 0 < ema_decay < 1 and 0 <= resnet_dropout < 1.")
    if not isinstance(settings["finetune_epochs"], int) or settings["finetune_epochs"] < 0:
        raise ValueError("finetune_epochs must be a nonnegative integer.")
    learning_rates = (settings["pretrain_lr"], settings["resnet_lr"], settings["finetune_lr"])
    penalties = (settings["weight_decay"], settings["variance_weight"])
    if min(learning_rates) <= 0 or min(penalties) < 0:
        raise ValueError("Learning rates must be positive and loss or decay weights nonnegative.")
    device = _training_device(settings["device"])
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if metrics is not None:
            # Start this measurement after any previously queued work on the device.
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    schema = fit_schema(X)
    inputs = [torch.from_numpy(values).to(device) for values in encode_inputs(X, schema)]
    # Isolate the seed and restore caller settings after fitting.
    old_threads = torch.get_num_threads()
    old_determinism = torch.are_deterministic_algorithms_enabled()
    old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices.append(device.index if device.index is not None else torch.cuda.current_device())
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(settings["seed"])
            torch.set_num_threads(settings["pretrain_threads"])
            torch.use_deterministic_algorithms(True)
            encoder = FeatureEncoder(schema, settings).to(device)
            if settings["pretrain_epochs"]:
                _pretrain(encoder, inputs, schema, settings, device)
            encoder.eval().requires_grad_(False)
            with torch.inference_mode():
                chunks = []
                for start in range(0, len(X), settings["inference_batch_size"]):
                    stop = start + settings["inference_batch_size"]
                    fields = encoder([values[start:stop] for values in inputs])[:, 1:, :]
                    chunks.append(fields.cpu().numpy())
                representations = np.concatenate(chunks, axis=0)
            head, mean, scale = fit_head(representations, labels.astype(np.int64), settings, device)
            if settings["finetune_epochs"]:
                _fine_tune(encoder, head, inputs, labels, mean, scale, settings, device)
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_determinism, warn_only=old_warn_only)

    if metrics is not None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = perf_counter() - started
        metrics.update(
            inference_parameters=sum(p.numel() for module in (encoder, head) for p in module.parameters()),
            training_wall_seconds=elapsed,
        )
        if device.type == "cuda":
            index = device.index if device.index is not None else torch.cuda.current_device()
            metrics.update(
                device=f"cuda:{index}",
                device_name=torch.cuda.get_device_name(device),
                peak_allocated_vram_bytes=torch.cuda.max_memory_allocated(device),
            )
        else:
            metrics.update(device="cpu", device_name=platform.processor() or platform.machine() or "CPU")

    arrays = {"representation_mean": np.asarray(mean), "representation_scale": np.asarray(scale)}
    for prefix, module in (("encoder", encoder), ("head", head)):
        for name, value in module.state_dict().items():
            arrays[f"{prefix}.{name}"] = value.detach().cpu().numpy()
    metadata = {"format_version": 1, "schema": schema, "config": settings}
    arrays["metadata"] = np.array(json.dumps(metadata, ensure_ascii=False))
    folder = Path(model_dir)
    folder.mkdir(parents=True, exist_ok=True)
    # A reader sees either the preceding complete model or the new complete model.
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".npz", delete=False) as handle:
            temp = Path(handle.name)
            np.savez(handle, **arrays)
        os.replace(temp, folder / "tjepa_resnet.npz")
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
