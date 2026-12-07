"""Supervised FT-Transformer control for the five-class cold-start experiment.

The field tokenizer is shared with the T-JEPA encoder. Each field attends to
all fields in the first block. Only CLS is queried in the final block because
the classifier uses only that token.
"""
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from .tjepa import FeatureEncoder


def choose_spec(full_schema, target):
    """Choose two-block dimensions from feature cardinalities and the parameter budget."""
    if target <= 5:
        raise ValueError("Expected a positive parameter budget larger than the five output biases")
    depth = 2
    category_rows = sum(len(levels) + 1 for levels in full_schema["levels"])
    token_rows = 3 * len(full_schema["numeric"]) + category_rows + len(full_schema["tokens"]) + 2
    # There are (token_rows + 7)*w + 5 tokenizer/head parameters. Each block
    # has 4*w*w + 9*w attention/normalization parameters and (3*w+2)*h
    # additional parameters for a ReGLU FFN with intermediate dimension h.
    # Start near the h=2*w ratio used by our reference FT implementation.
    linear = token_rows + 7 + 13 * depth
    raw_width = 2 * (target - 5) / (linear + sqrt(linear ** 2 + 40 * depth * (target - 5)))
    width = max(8, 8 * round(raw_width / 8))
    fixed = (token_rows + 7) * width + 5 + depth * (4 * width ** 2 + 9 * width)
    raw_hidden = (target - fixed) / (depth * (3 * width + 2))
    hidden = max(8, 8 * round(raw_hidden / 8))
    return {"width": width, "heads": 4, "depth": depth, "ffn_hidden": hidden}


class FieldAttentionBlock(nn.Module):
    def __init__(self, width, heads, hidden, final):
        super().__init__()
        self.heads = heads
        self.final = final
        self.attention_norm = nn.LayerNorm(width)
        if final:
            self.query = nn.Linear(width, width)
            self.key_value = nn.Linear(width, 2 * width)
        else:
            self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.ffn_norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, 2 * hidden)
        self.contract = nn.Linear(hidden, width)

    def _split_heads(self, tokens):
        batch, fields, width = tokens.shape
        return tokens.reshape(batch, fields, self.heads, width // self.heads).transpose(1, 2)

    def forward(self, tokens):
        normalized = self.attention_norm(tokens)
        if self.final:
            query = self.query(normalized[:, :1])
            key, value = self.key_value(normalized).chunk(2, dim=-1)
            residual = tokens[:, :1]
        else:
            query, key, value = self.qkv(normalized).chunk(3, dim=-1)
            residual = tokens

        attended = F.scaled_dot_product_attention(
            self._split_heads(query), self._split_heads(key), self._split_heads(value),
        )
        attended = attended.transpose(1, 2).reshape(residual.shape)
        output = residual + self.projection(attended)
        activation, gate = self.expand(self.ffn_norm(output)).chunk(2, dim=-1)
        return output + self.contract(F.relu(activation) * gate)


class FTTransformer(nn.Module):
    def __init__(self, schema, spec):
        super().__init__()
        width = spec["width"]
        heads = spec["heads"]
        depth = spec["depth"]
        hidden = spec["ffn_hidden"]
        if min(width, heads, depth, hidden) < 1 or width % heads:
            raise ValueError("Expected positive dimensions and a token width divisible by the number of heads")
        # With no attention blocks, FeatureEncoder performs only field tokenization.
        self.tokenizer = FeatureEncoder(schema, {"embedding_dim": width, "encoder_blocks": 0})
        self.blocks = nn.ModuleList([
            FieldAttentionBlock(width, heads, hidden, final=i == depth - 1) for i in range(depth)
        ])
        self.norm = nn.LayerNorm(width)
        self.classifier = nn.Linear(width, 5)

    def forward(self, numeric, missing=None, categories=None, attributes=None):
        inputs = numeric if missing is None else (numeric, missing, categories, attributes)
        tokens = self.tokenizer(inputs)
        for block in self.blocks:
            tokens = block(tokens)
        return self.classifier(F.relu(self.norm(tokens[:, 0])))


def build_model(schema, spec):
    """Construct a randomly initialized supervised model; the shared trainer supplies its seed."""
    return FTTransformer(schema, spec)
