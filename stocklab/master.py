"""StockLab adaptation of https://github.com/SJTU-DMTai/MASTER."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .panel import FEATURE_NAMES


class AttentionBlock(nn.Module):
    def __init__(self, width, heads, temporal):
        super().__init__()
        self.heads = heads
        self.scale = 1.0 if temporal else (width // heads) ** -0.5
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.post = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(width, width),
            nn.Dropout(0.2),
        )

    def forward(self, x):
        # Independent sequences along the penultimate axis, never across forecasts.
        batch, groups, length, width = x.shape
        x = self.norm(x)
        parts = self.qkv(x).reshape(
            batch * groups, length, 3, self.heads, width // self.heads
        )
        q, k, v = parts.permute(2, 0, 3, 1, 4).unbind()
        attention = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = self.post(x + attention.transpose(1, 2).reshape_as(x))
        return out + self.ff(out)


class MASTER(nn.Module):
    def __init__(self, width=32, features=len(FEATURE_NAMES), factor_count=0):
        super().__init__()
        self.gate = nn.Linear(3 * 2 * features, features)
        self.embed = nn.Linear(features, width)
        phase = torch.arange(15)[:, None] * torch.exp(
            -math.log(10000) * torch.arange(0, width, 2) / width
        )
        self.register_buffer(
            "position", torch.stack((phase.sin(), phase.cos()), -1).flatten(1)
        )
        self.time = AttentionBlock(width, 4, True)
        self.stocks = AttentionBlock(width, 2, False)
        self.pool = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 1)
        self.factor_encoder = None
        if factor_count:
            self.factor_encoder = nn.Sequential(
                nn.Linear(factor_count, 32),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(32, width, bias=False),
            )
            # Start from the temporal prediction and learn a correction.
            nn.init.zeros_(self.factor_encoder[-1].weight)

    def forward(self, x, factors=None):
        # Proxy for external market indices using historical cross-sectional statistics.
        stats = torch.cat((x.mean(1), x.std(1, correction=0)), -1)
        market = torch.cat([stats[:, -days:].mean(1) for days in (1, 5, 15)], -1)
        weights = self.gate(market).div(5).softmax(-1) * x.size(-1)
        h = self.time(self.embed(x * weights[:, None, None]) + self.position)
        h = self.stocks(h.transpose(1, 2)).transpose(1, 2)
        keys = self.pool(h)
        importance = (keys * keys[:, :, -1:]).sum(-1).softmax(-1)
        pooled = (h * importance.unsqueeze(-1)).sum(2)
        if self.factor_encoder is not None:
            if factors is None or factors.shape[:2] != x.shape[:2] or factors.ndim != 3:
                raise ValueError(
                    "Expected one factor vector per forecast date and stock"
                )
            pooled = pooled + self.factor_encoder(factors)
        return self.head(pooled).squeeze(-1)


def standardize_daily(returns, traded):
    count = traded.sum(1, keepdim=True).clamp_min(1)
    mean = (returns * traded).sum(1, keepdim=True) / count
    centered = (returns - mean) * traded
    std = (centered.square().sum(1, keepdim=True) / count).sqrt()
    valid = std.squeeze(1) > 1e-12
    if not valid.any():
        raise ValueError("No training dates with cross-sectional variation")
    return centered / std.clamp_min(1e-12), valid, std[valid].mean().item()


def masked_mse(
    prediction: torch.Tensor, target: torch.Tensor, traded: torch.Tensor
) -> torch.Tensor:
    squared = (prediction - target).square()
    return (squared * traded).sum() / traded.sum().clamp_min(1)
