"""Pluggable neural architectures for 15-day temporal + cross-stock modeling."""
from __future__ import annotations

import torch
import torch.nn as nn


class MLPModel(nn.Module):
    def __init__(self, n_features: int, lookback: int = 15, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(lookback * n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        return self.net(x.reshape(B, N, L * F)).squeeze(-1)


class GRUModel(nn.Module):
    def __init__(self, n_features: int, hidden_dim: int = 48, num_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        h = self.in_proj(x.reshape(B * N, L, F))
        out, _ = self.gru(h)
        return self.head(out[:, -1, :]).reshape(B, N)


class GRUCrossStockAttn(nn.Module):
    """15-day GRU temporal encoder + Cross-Stock Self-Attention across 308 stocks."""

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 48,
        n_heads: int = 4,
        cs_layers: int = 1,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.cs_blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=hidden_dim,
                    nhead=n_heads,
                    dim_feedforward=hidden_dim * 2,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(cs_layers)
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        h = self.in_proj(x.reshape(B * N, L, F))
        out, _ = self.gru(h)
        temporal = out[:, -1, :].reshape(B, N, -1)
        cs = temporal
        for blk in self.cs_blocks:
            cs = blk(cs)
        # Concatenate stock's own embedding and its cross-sectional residual (alpha relative to peers)
        fused = torch.cat([temporal, cs - temporal], dim=-1)
        return self.head(fused).squeeze(-1)


class MasterMarketGatedGRU(nn.Module):
    """Market-Guided Feature Gating + Temporal GRU + Cross-Stock Attention (MASTER-inspired).

    Computes a strictly causal day-t market regime vector from cross-sectional statistics
    (mean & std of raw/unnormalized features across the 308 stocks) to dynamically gate
    feature importance under different market regimes before temporal & peer encoding.
    """

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 48,
        n_heads: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(n_features * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_features),
            nn.Sigmoid(),
        )
        self.in_proj = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.temp_attn = nn.Linear(hidden_dim, 1)
        self.cs_block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, L, F]
        B, N, L, F = x.shape
        # Day-t market state summary across the 308 stocks over the 15-day window
        mkt_mean = x.mean(dim=1)                  # [B, L, F]
        mkt_std = x.std(dim=1, unbiased=False)    # [B, L, F]
        mkt_state = torch.cat([mkt_mean, mkt_std], dim=-1)  # [B, L, 2F]
        gate = 2.0 * self.gate_net(mkt_state).unsqueeze(1)  # [B, 1, L, F]

        x_gated = x * gate
        h = self.in_proj(x_gated.reshape(B * N, L, F))
        out, _ = self.gru(h)  # [B*N, L, D]
        # Attention pooling over the 15 days + last step residual
        w = torch.softmax(self.temp_attn(out), dim=1)
        temporal = (0.5 * (out * w).sum(dim=1) + 0.5 * out[:, -1, :]).reshape(B, N, -1)
        cs = self.cs_block(temporal)
        fused = torch.cat([temporal, cs - temporal], dim=-1)
        return self.head(fused).squeeze(-1)


class TCNCrossStockAttn(nn.Module):
    """Multi-scale causal 1D Conv (kernels 3 & 5) + Cross-Stock Self-Attention."""

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 48,
        n_heads: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.conv_k3 = nn.Conv1d(n_features, hidden_dim // 2, kernel_size=3, padding=2)
        self.conv_k5 = nn.Conv1d(n_features, hidden_dim // 2, kernel_size=5, padding=4)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=2)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.cs_block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        xt = x.reshape(B * N, L, F).transpose(1, 2)  # [B*N, F, L]
        # Causal trim to length L
        h3 = self.conv_k3(xt)[:, :, :L]
        h5 = self.conv_k5(xt)[:, :, :L]
        h = torch.cat([h3, h5], dim=1)
        h = self.drop(self.act(self.norm1(h.transpose(1, 2)))).transpose(1, 2)
        h2 = self.conv2(h)[:, :, :L]
        h2 = self.act(self.norm2((h + h2).transpose(1, 2)))  # [B*N, L, D]
        temporal = (0.5 * h2[:, -1, :] + 0.5 * h2.mean(dim=1)).reshape(B, N, -1)
        cs = self.cs_block(temporal)
        fused = torch.cat([temporal, cs - temporal], dim=-1)
        return self.head(fused).squeeze(-1)


class TemporalTransformerCrossStock(nn.Module):
    """Dual-axis Transformer: Day-Level Temporal Self-Attention (15d) + Cross-Stock Self-Attention (308 stocks)."""

    def __init__(
        self,
        n_features: int,
        lookback: int = 15,
        hidden_dim: int = 48,
        n_heads: int = 4,
        dropout: float = 0.25,
        market_gate: bool = False,
        static_gate: bool = False,
    ):
        super().__init__()
        self.static_gate_logits = nn.Parameter(torch.zeros(1, 1, 1, n_features)) if static_gate else None
        if market_gate and not static_gate:
            self.gate_net = nn.Sequential(
                nn.Linear(n_features * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, n_features),
                nn.Sigmoid(),
            )
        else:
            self.gate_net = None

        self.in_proj = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, lookback, hidden_dim) * 0.02)
        self.temp_block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cs_block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        if self.static_gate_logits is not None:
            x = x * (2.0 * torch.sigmoid(self.static_gate_logits))
        elif self.gate_net is not None:
            mkt_mean = x.mean(dim=1)
            mkt_std = x.std(dim=1, unbiased=False)
            gate = 2.0 * self.gate_net(torch.cat([mkt_mean, mkt_std], dim=-1)).unsqueeze(1)
            x = x * gate
        h = self.in_proj(x.reshape(B * N, L, F)) + self.pos_emb[:, :L, :]
        ht = self.temp_block(h)
        temporal = (0.5 * ht[:, -1, :] + 0.5 * ht.mean(dim=1)).reshape(B, N, -1)
        cs = self.cs_block(temporal)
        fused = torch.cat([temporal, cs - temporal], dim=-1)
        return self.head(fused).squeeze(-1)


class TemporalTransformerOnly(nn.Module):
    """Vanilla Temporal-Axis Transformer (15 trading days as tokens, NO cross-stock attention)."""

    def __init__(
        self,
        n_features: int,
        lookback: int = 15,
        hidden_dim: int = 48,
        n_heads: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, lookback, hidden_dim) * 0.02)
        self.temp_block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        h = self.in_proj(x.reshape(B * N, L, F)) + self.pos_emb[:, :L, :]
        ht = self.temp_block(h)
        pooled = 0.5 * ht[:, -1, :] + 0.5 * ht.mean(dim=1)
        return self.head(pooled).reshape(B, N)


class PatchTSTModel(nn.Module):
    """PatchTST-style temporal patching (groups local 5-day patches to denoise short-horizon series)."""

    def __init__(
        self,
        n_features: int,
        lookback: int = 15,
        patch_len: int = 5,
        stride: int = 2,
        hidden_dim: int = 48,
        n_heads: int = 4,
        dropout: float = 0.25,
        use_cs_attn: bool = False,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.n_patches = (lookback - patch_len) // stride + 1
        self.use_cs_attn = use_cs_attn

        self.patch_proj = nn.Sequential(
            nn.Linear(patch_len * n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, hidden_dim) * 0.02)
        self.patch_block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        if use_cs_attn:
            self.cs_block = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=n_heads,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            head_in = hidden_dim * 2
        else:
            self.cs_block = None
            head_in = hidden_dim

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(dropout),
            nn.Linear(head_in, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, L, F]
        B, N, L, F = x.shape
        x_flat = x.reshape(B * N, L, F)
        # Unfold along time axis -> [B*N, n_patches, F, patch_len] -> [B*N, n_patches, patch_len*F]
        patches = x_flat.unfold(dimension=1, size=self.patch_len, step=self.stride)
        patches = patches.reshape(B * N, self.n_patches, self.patch_len * F)
        h = self.patch_proj(patches) + self.pos_emb
        hp = self.patch_block(h)
        stock_repr = (0.6 * hp[:, -1, :] + 0.4 * hp.mean(dim=1)).reshape(B, N, -1)

        if self.cs_block is not None:
            cs = self.cs_block(stock_repr)
            fused = torch.cat([stock_repr, cs - stock_repr], dim=-1)
            return self.head(fused).squeeze(-1)
        return self.head(stock_repr).squeeze(-1)


class ITransformerModel(nn.Module):
    """ICLR'24 iTransformer (Variate-Axis Attention) with optional Cross-Stock Transformer (Dual-Axis).

    Instead of attending across 15 noisy time steps, embeds each variate's complete 15-day trajectory
    into one token (preserving exact temporal order) and applies Self-Attention across variates.
    When `use_cs_attn=True`, stacks a second Cross-Stock Transformer across all 308 stocks on day t.
    """

    def __init__(
        self,
        n_features: int,
        lookback: int = 15,
        hidden_dim: int = 48,
        n_heads: int = 4,
        dropout: float = 0.25,
        use_cs_attn: bool = False,
        market_gate: bool = False,
    ):
        super().__init__()
        self.use_cs_attn = use_cs_attn
        self.market_gate = market_gate

        if market_gate:
            self.gate_net = nn.Sequential(
                nn.Linear(n_features * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, n_features),
                nn.Sigmoid(),
            )
        else:
            self.gate_net = None

        # Embed each variate's 15-day trajectory -> D (strictly order-preserving!)
        self.var_embed = nn.Sequential(
            nn.Linear(lookback, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.var_id_emb = nn.Parameter(torch.randn(1, n_features, hidden_dim) * 0.02)
        self.var_block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # Learnable attention pooling across variate tokens
        self.var_pool = nn.Linear(hidden_dim, 1)

        if use_cs_attn:
            self.cs_block = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=n_heads,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            head_in = hidden_dim * 2
        else:
            self.cs_block = None
            head_in = hidden_dim

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(dropout),
            nn.Linear(head_in, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, L, F]
        B, N, L, F = x.shape
        if self.gate_net is not None:
            mkt_mean = x.mean(dim=1)                  # [B, L, F]
            mkt_std = x.std(dim=1, unbiased=False)    # [B, L, F]
            gate = 2.0 * self.gate_net(torch.cat([mkt_mean, mkt_std], dim=-1)).unsqueeze(1)
            x = x * gate

        # Invert axes: [B, N, L, F] -> [B*N, F, L] (F variate tokens of length L)
        xv = x.permute(0, 1, 3, 2).reshape(B * N, F, L)
        hv = self.var_embed(xv) + self.var_id_emb     # [B*N, F, D]
        hv = self.var_block(hv)                       # Variate-Axis Self-Attention
        w = torch.softmax(self.var_pool(hv), dim=1)   # [B*N, F, 1]
        stock_repr = (hv * w).sum(dim=1).reshape(B, N, -1)  # [B, N, D]

        if self.cs_block is not None:
            cs = self.cs_block(stock_repr)            # Cross-Stock Self-Attention across 308 stocks
            fused = torch.cat([stock_repr, cs - stock_repr], dim=-1)
            return self.head(fused).squeeze(-1)
        return self.head(stock_repr).squeeze(-1)


class DualTransformerNewsGate(nn.Module):
    """Price-Backbone Dual-Axis Transformer + Sparse Gated Residual News Branch.

    Key design principle (motivated by Phase-1 negative ablation on naive concatenation):
      - The strong Price Backbone (`TemporalTransformerCrossStock` with market gating) operates
        PURELY on the `n_price_features` price channels so noisy news never corrupts price ranking.
      - A lightweight News Branch processes the remaining `F - n_price_features` news/NLP channels
        and outputs a residual correction gated by a conservatively initialized sigmoid gate (bias=-2.0),
        activating primarily on high-relevance / high-surprise news events.
    """

    def __init__(
        self,
        n_features: int,
        n_price_features: int = 11,
        lookback: int = 15,
        hidden_dim: int = 48,
        news_dim: int = 16,
        n_heads: int = 4,
        dropout: float = 0.25,
        market_gate: bool = True,
    ):
        super().__init__()
        self.n_price = n_price_features
        self.n_news = n_features - n_price_features
        assert self.n_news > 0, "DualTransformerNewsGate requires news channels beyond n_price_features."

        # 1. Pure Price Backbone (identical to our Val-Champion s3_04)
        self.market_gate = market_gate
        if market_gate:
            self.gate_net = nn.Sequential(
                nn.Linear(self.n_price * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.n_price),
                nn.Sigmoid(),
            )
        else:
            self.gate_net = None

        self.in_proj = nn.Sequential(
            nn.Linear(self.n_price, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, lookback, hidden_dim) * 0.02)
        self.temp_block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cs_block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.price_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 1),
        )

        # 2. Lightweight Causal News Residual Branch
        self.news_proj = nn.Sequential(
            nn.Linear(self.n_news, news_dim),
            nn.LayerNorm(news_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Learnable decay weights over the 15-day news history (emphasizing recent 1-5 days)
        self.news_time_attn = nn.Linear(news_dim, 1)
        self.news_delta = nn.Sequential(
            nn.LayerNorm(news_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(news_dim * 2, 1),
        )
        # Conservative sparse gate initialized near ~0.12 so news starts as a gentle residual
        self.news_gate = nn.Linear(hidden_dim * 2 + news_dim * 2, 1)
        nn.init.zeros_(self.news_gate.weight)
        nn.init.constant_(self.news_gate.bias, -2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        x_p = x[..., : self.n_price]
        x_n = x[..., self.n_price :]

        if self.gate_net is not None:
            mkt_mean = x_p.mean(dim=1)
            mkt_std = x_p.std(dim=1, unbiased=False)
            gate_p = 2.0 * self.gate_net(torch.cat([mkt_mean, mkt_std], dim=-1)).unsqueeze(1)
            x_p = x_p * gate_p

        h = self.in_proj(x_p.reshape(B * N, L, self.n_price)) + self.pos_emb[:, :L, :]
        ht = self.temp_block(h)
        temporal = (0.5 * ht[:, -1, :] + 0.5 * ht.mean(dim=1)).reshape(B, N, -1)
        cs = self.cs_block(temporal)
        price_fused = torch.cat([temporal, cs - temporal], dim=-1)  # [B, N, 2D]
        price_pred = self.price_head(price_fused).squeeze(-1)       # [B, N]

        # News branch: combine today's news embedding + attention-pooled 15d news history
        hn = self.news_proj(x_n.reshape(B * N, L, self.n_news))     # [B*N, L, Dn]
        wn = torch.softmax(self.news_time_attn(hn), dim=1)
        news_hist = (hn * wn).sum(dim=1).reshape(B, N, -1)
        news_today = hn[:, -1, :].reshape(B, N, -1)
        news_repr = torch.cat([news_today, news_hist], dim=-1)      # [B, N, 2Dn]

        delta = self.news_delta(news_repr).squeeze(-1)
        g = torch.sigmoid(self.news_gate(torch.cat([price_fused, news_repr], dim=-1))).squeeze(-1)
        return price_pred + g * delta


class TrueMarketGatedDualTransformer(nn.Module):
    """Dual-Axis Temporal+CrossStock Transformer modulated by TRUE un-zscored Market Regime State.

    Key scientific insight from Sprint 4:
      In s4_03, even post-zscore residual tail statistics gave +0.0080 Test IC gain (+0.0646 -> +0.0726).
      Here we feed the TRUE causal daily market regime vector `m: [B, L, M]` (actual market return,
      cross-sectional dispersion, market amplitude, market volume, breadth, and optionally market-wide
      news regime!) into a FiLM-style feature gate + post-temporal regime modulator, while keeping
      individual stock tokens strictly noise-free.
    """

    def __init__(
        self,
        n_features: int,
        market_dim: int,
        lookback: int = 15,
        hidden_dim: int = 48,
        n_heads: int = 4,
        cs_layers: int = 1,
        dropout: float = 0.25,
        use_attn_pool: bool = False,
        use_film_post: bool = False,
    ):
        super().__init__()
        self.market_dim = market_dim
        self.use_attn_pool = use_attn_pool
        self.use_film_post = use_film_post

        # Input feature gate driven by TRUE market regime + residual tail state
        self.gate_net = nn.Sequential(
            nn.Linear(market_dim + n_features * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, n_features),
            nn.Sigmoid(),
        )

        self.in_proj = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, lookback, hidden_dim) * 0.02)
        self.temp_block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        if use_attn_pool:
            self.temp_pool = nn.Linear(hidden_dim, 1)
        else:
            self.temp_pool = None

        self.cs_blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=hidden_dim,
                    nhead=n_heads,
                    dim_feedforward=hidden_dim * 2,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(cs_layers)
            ]
        )

        if use_film_post:
            # Market regime modulates final alpha representation (e.g. reversal strength in high-vol vs low-vol)
            self.post_gate = nn.Sequential(
                nn.Linear(market_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.Sigmoid(),
            )
        else:
            self.post_gate = None

        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 1),
        )

    def forward(self, x: torch.Tensor, m: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, N, L, F], m: [B, L, M]
        B, N, L, F = x.shape
        x_mean = x.mean(dim=1)                  # [B, L, F]
        x_std = x.std(dim=1, unbiased=False)    # [B, L, F]
        if m is not None:
            gate_in = torch.cat([m, x_mean, x_std], dim=-1)  # [B, L, M + 2F]
        else:
            gate_in = torch.cat([x_mean, x_std], dim=-1)
        gate = 2.0 * self.gate_net(gate_in).unsqueeze(1)     # [B, 1, L, F]
        x_gated = x * gate

        h = self.in_proj(x_gated.reshape(B * N, L, F)) + self.pos_emb[:, :L, :]
        ht = self.temp_block(h)
        if self.temp_pool is not None:
            w = torch.softmax(self.temp_pool(ht), dim=1)
            temporal = (0.5 * ht[:, -1, :] + 0.5 * (ht * w).sum(dim=1)).reshape(B, N, -1)
        else:
            temporal = (0.5 * ht[:, -1, :] + 0.5 * ht.mean(dim=1)).reshape(B, N, -1)

        cs = temporal
        for blk in self.cs_blocks:
            cs = blk(cs)
        fused = torch.cat([temporal, cs - temporal], dim=-1)  # [B, N, 2D]

        if self.post_gate is not None and m is not None:
            # Use day-t market regime vector to modulate the cross-sectional alpha representation
            pg = 2.0 * self.post_gate(m[:, -1, :]).unsqueeze(1)  # [B, 1, 2D]
            fused = fused * pg

        return self.head(fused).squeeze(-1)


class DecomposedDualHeadTransformer(nn.Module):
    """Market-Gated Dual-Axis Transformer with explicit Overnight + Intraday decomposed heads
    and optional Multi-Horizon (H=2, 3) auxiliary supervision heads.

    Directly motivated by our Direction-1 & Direction-3 discoveries:
      - Overnight Gap log(O_{t+1}/C_t) has ~1/9 the variance of Intraday log(C_{t+1}/O_{t+1})
        yet 2.5x higher ICIR (+0.60 vs +0.23). Decoupling them prevents intraday variance from
        drowning out overnight opening-auction gradients.
      - Optional H=2,3 auxiliary heads act as multi-task regularizers matching our 5-day decay curve.
    """

    def __init__(
        self,
        n_features: int,
        lookback: int = 15,
        hidden_dim: int = 48,
        n_heads: int = 4,
        dropout: float = 0.25,
        market_gate: bool = True,
        multi_horizon: bool = False,
    ):
        super().__init__()
        self.multi_horizon = multi_horizon
        if market_gate:
            self.gate_net = nn.Sequential(
                nn.Linear(n_features * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, n_features),
                nn.Sigmoid(),
            )
        else:
            self.gate_net = None

        self.in_proj = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, lookback, hidden_dim) * 0.02)
        self.temp_block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cs_block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.shared_norm = nn.LayerNorm(hidden_dim * 2)
        self.head_drop = nn.Dropout(dropout)

        # Disentangled Overnight Gap head and Next-Day Intraday head -> sum = Total C2C prediction
        self.head_ov = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.head_intra = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Learnable combination weight initialized at (1.0, 1.0) so total = ov + intra
        self.mix_ov = nn.Parameter(torch.tensor(1.0))
        self.mix_intra = nn.Parameter(torch.tensor(1.0))

        if multi_horizon:
            self.head_h2 = nn.Linear(hidden_dim * 2, 1)
            self.head_h3 = nn.Linear(hidden_dim * 2, 1)
        else:
            self.head_h2 = None
            self.head_h3 = None

    def forward(self, x: torch.Tensor, return_components: bool = False):
        B, N, L, F = x.shape
        if self.gate_net is not None:
            mkt_mean = x.mean(dim=1)
            mkt_std = x.std(dim=1, unbiased=False)
            gate = 2.0 * self.gate_net(torch.cat([mkt_mean, mkt_std], dim=-1)).unsqueeze(1)
            x = x * gate

        h = self.in_proj(x.reshape(B * N, L, F)) + self.pos_emb[:, :L, :]
        ht = self.temp_block(h)
        temporal = (0.5 * ht[:, -1, :] + 0.5 * ht.mean(dim=1)).reshape(B, N, -1)
        cs = self.cs_block(temporal)
        fused = self.head_drop(self.shared_norm(torch.cat([temporal, cs - temporal], dim=-1)))

        p_ov = self.head_ov(fused).squeeze(-1)
        p_intra = self.head_intra(fused).squeeze(-1)
        p_tot = self.mix_ov * p_ov + self.mix_intra * p_intra

        if return_components:
            out = {"total": p_tot, "ov": p_ov, "intra": p_intra}
            if self.multi_horizon and self.head_h2 is not None and self.head_h3 is not None:
                out["h2"] = self.head_h2(fused).squeeze(-1)
                out["h3"] = self.head_h3(fused).squeeze(-1)
            return out
        return p_tot


def build_nn_model(arch: str, n_features: int, lookback: int, params: dict) -> nn.Module:
    hidden_dim = int(params.get("hidden_dim", 48))
    dropout = float(params.get("dropout", 0.25))
    n_heads = int(params.get("n_heads", 4))

    if arch == "mlp":
        return MLPModel(n_features, lookback=lookback, hidden_dim=hidden_dim, dropout=dropout)
    if arch == "gru":
        return GRUModel(n_features, hidden_dim=hidden_dim, num_layers=int(params.get("num_layers", 1)), dropout=dropout)
    if arch == "gru_csattn":
        return GRUCrossStockAttn(
            n_features,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            cs_layers=int(params.get("cs_layers", 1)),
            dropout=dropout,
        )
    if arch == "master_gru":
        return MasterMarketGatedGRU(n_features, hidden_dim=hidden_dim, n_heads=n_heads, dropout=dropout)
    if arch == "tcn_csattn":
        return TCNCrossStockAttn(n_features, hidden_dim=hidden_dim, n_heads=n_heads, dropout=dropout)
    if arch == "temporal_transformer":
        return TemporalTransformerOnly(
            n_features, lookback=lookback, hidden_dim=hidden_dim, n_heads=n_heads, dropout=dropout
        )
    if arch == "transformer_csattn":
        return TemporalTransformerCrossStock(
            n_features,
            lookback=lookback,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            dropout=dropout,
            market_gate=bool(params.get("market_gate", False)),
            static_gate=bool(params.get("static_gate", False)),
        )
    if arch == "transformer_csattn_newsgate":
        return DualTransformerNewsGate(
            n_features=n_features,
            n_price_features=int(params.get("n_price_features", 11)),
            lookback=lookback,
            hidden_dim=hidden_dim,
            news_dim=int(params.get("news_dim", 16)),
            n_heads=n_heads,
            dropout=dropout,
            market_gate=bool(params.get("market_gate", True)),
        )
    if arch == "decomposed_dualtf":
        return DecomposedDualHeadTransformer(
            n_features=n_features,
            lookback=lookback,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            dropout=dropout,
            market_gate=bool(params.get("market_gate", True)),
            multi_horizon=bool(params.get("multi_horizon", False)),
        )
    if arch == "true_mktgate_transformer":
        return TrueMarketGatedDualTransformer(
            n_features=n_features,
            market_dim=int(params.get("market_dim", 0)),
            lookback=lookback,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            cs_layers=int(params.get("cs_layers", 1)),
            dropout=dropout,
            use_attn_pool=bool(params.get("use_attn_pool", False)),
            use_film_post=bool(params.get("use_film_post", False)),
        )
    if arch == "patchtst":
        return PatchTSTModel(
            n_features,
            lookback=lookback,
            patch_len=int(params.get("patch_len", 5)),
            stride=int(params.get("stride", 2)),
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            dropout=dropout,
            use_cs_attn=bool(params.get("use_cs_attn", False)),
        )
    if arch == "itransformer":
        return ITransformerModel(
            n_features,
            lookback=lookback,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            dropout=dropout,
            use_cs_attn=False,
            market_gate=bool(params.get("market_gate", False)),
        )
    if arch == "itransformer_csattn":
        return ITransformerModel(
            n_features,
            lookback=lookback,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            dropout=dropout,
            use_cs_attn=True,
            market_gate=bool(params.get("market_gate", False)),
        )
    raise ValueError(f"Unknown NN architecture: {arch}")
