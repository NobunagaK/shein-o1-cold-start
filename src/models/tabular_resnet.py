"""Train a residual classifier on frozen, contextualized feature tokens."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, width, hidden, dropout):
        super().__init__()
        self.norm = nn.BatchNorm1d(width)
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features):
        branch = self.norm(features)
        branch = self.dropout(F.relu(self.fc1(branch)))
        return features + self.fc2(branch)


class TabularResNet(nn.Module):
    """Project all flattened field tokens and predict logits in D, C, B, A, S order."""

    def __init__(self, input_size, width=64, hidden=96, blocks=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(input_size, width)
        self.blocks = nn.ModuleList(
            ResidualBlock(width, hidden, dropout) for _ in range(blocks)
        )
        self.outnorm = nn.BatchNorm1d(width)
        self.out = nn.Linear(width, 5)

    def forward(self, standardized_features):
        features = self.proj(standardized_features)
        for block in self.blocks:
            features = block(features)
        return self.out(F.relu(self.outnorm(features)))


def fit_head(representations, labels, config, device):
    """Fit the projection and classifier, and return their training-set scaling."""
    if isinstance(representations, torch.Tensor):
        representations = representations.detach().cpu().numpy()
    values = np.asarray(representations, dtype=np.float32)
    if values.ndim != 3 or any(size == 0 for size in values.shape):
        raise ValueError("Expected non-empty representations with shape (rows, fields, dimensions)")
    if not np.isfinite(values).all():
        raise ValueError("Representations contain a non-finite value")

    labels = np.asarray(labels)
    if labels.shape != (len(values),) or not np.isin(labels, np.arange(5)).all():
        raise ValueError("Expected one tier label from 0 through 4 for each training row")
    values = values.reshape(len(values), -1)
    mean = values.mean(axis=0)
    scale = np.maximum(values.std(axis=0), 1e-5)
    standardized = np.clip((values - mean) / scale, -6, 6)
    device = torch.device(device)
    features = torch.from_numpy(standardized).to(device)
    targets = torch.as_tensor(labels, dtype=torch.long, device=device)

    if device.type == "cpu":
        torch.set_num_threads(config["resnet_threads"])
    seed = config["seed"]
    torch.manual_seed(seed)
    model = TabularResNet(
        features.shape[1],
        width=config["resnet_width"],
        hidden=config["resnet_hidden"],
        blocks=config["resnet_blocks"],
        dropout=config["resnet_dropout"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["resnet_lr"], weight_decay=config["weight_decay"]
    )
    shuffle = torch.Generator(device="cpu").manual_seed(10_000 + seed)
    batch_norms = [module for module in model.modules() if isinstance(module, nn.BatchNorm1d)]
    model.train()
    for _ in range(config["resnet_epochs"]):
        order = torch.randperm(len(targets), generator=shuffle)
        for batch in order.split(config["resnet_batch_size"]):
            # A singleton still contributes a gradient, using the running batch statistics.
            for norm in batch_norms:
                norm.train(len(batch) > 1)
            indices = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(features[indices]), targets[indices])
            loss.backward()
            optimizer.step()
    return model.eval(), mean, scale
