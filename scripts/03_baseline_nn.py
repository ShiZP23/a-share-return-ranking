"""Step 3: Deep Learning Baselines (MLP, GRU, GRU+CrossStockAttention) & Loss Function Ablation.

Compares:
  1. MLP_MSE                (mirrors course Slide 6 naive baseline)
  2. MLP_PairwiseRank       (mirrors course Slide 8 pairwise ranking loss)
  3. GRU_MSE                (15-day sequence encoder with MSE loss)
  4. GRU_IC_MSE             (15-day sequence encoder with joint IC + MSE loss)
  5. GRU_CSAttn_IC_MSE      (15-day GRU + Cross-Stock Self-Attention across 308 stocks)
  6. GRU_CSAttn_PriceOnly   (ablation without news channels)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import LOOKBACK_DAYS, RANDOM_SEED, RESULTS_DIR, SPLIT_NAMES
from src.data import load_prices
from src.features import NEWS_DAILY_COLS, PRICE_DAILY_COLS, build_feature_panel
from src.losses import (
    combined_ic_mse_loss,
    cross_sectional_ic_loss,
    masked_mse_loss,
    pairwise_ranking_loss,
)
from src.metrics import compute_daily_metrics, format_metrics_line

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_daily_tensors(
    df: pd.DataFrame,
    seq_cols: List[str],
    lookback: int = LOOKBACK_DAYS,
) -> Dict[str, object]:
    """Construct balanced [T, N, F] tensor with cross-sectional z-scoring per day."""
    dates = sorted(df["date"].unique())
    tickers = sorted(df["clean_ticker"].unique())
    T, N, F = len(dates), len(tickers), len(seq_cols)

    # Sort deterministically by (date, clean_ticker)
    panel = df.sort_values(["date", "clean_ticker"]).reset_index(drop=True)
    assert len(panel) == T * N, f"Panel not balanced: {len(panel)} != {T}*{N}"

    X_raw = panel[seq_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    X_raw = X_raw.reshape(T, N, F)

    # Cross-sectional z-score per day t and feature f (zero temporal leakage!)
    mean = X_raw.mean(axis=1, keepdims=True)
    std = X_raw.std(axis=1, keepdims=True)
    X_norm = np.clip((X_raw - mean) / (std + 1e-6), -5.0, 5.0).astype(np.float32)

    y_mat = panel["target_log_ret"].fillna(0.0).to_numpy(dtype=np.float32).reshape(T, N)
    valid_mat = panel["is_valid_target"].to_numpy(dtype=np.float32).reshape(T, N)
    split_per_day = panel["split"].to_numpy().reshape(T, N)[:, 0]

    # Build sliding windows for t = lookback-1 .. T-1: X_win[t] = X_norm[t-lookback+1 : t+1] -> [N, L, F]
    valid_day_indices = {s: [] for s in SPLIT_NAMES}
    for t in range(lookback - 1, T):
        if valid_mat[t].sum() >= 10:
            valid_day_indices[str(split_per_day[t])].append(t)

    return {
        "X_norm": X_norm,          # [T, N, F]
        "y_mat": y_mat,            # [T, N]
        "valid_mat": valid_mat,    # [T, N]
        "dates": dates,
        "tickers": tickers,
        "split_indices": valid_day_indices,
        "lookback": lookback,
    }


def gather_batch(data: Dict[str, object], day_indices: List[int], device: torch.device):
    """Gather [B, N, L, F], [B, N], [B, N] tensors for a list of trading day indices."""
    X_norm: np.ndarray = data["X_norm"]  # [T, N, F]
    y_mat: np.ndarray = data["y_mat"]
    valid_mat: np.ndarray = data["valid_mat"]
    L: int = data["lookback"]

    x_list = [X_norm[t - L + 1 : t + 1].transpose(1, 0, 2) for t in day_indices]  # each [N, L, F]
    x = torch.from_numpy(np.stack(x_list, axis=0)).to(device)                     # [B, N, L, F]
    y = torch.from_numpy(y_mat[day_indices]).to(device)                           # [B, N]
    m = torch.from_numpy(valid_mat[day_indices]).to(device)                       # [B, N]
    return x, y, m


class NaiveMLP(nn.Module):
    """Single hidden layer MLP with ReLU + Dropout (mirrors Slide 6 baseline)."""
    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, L, F]
        B, N, L, F = x.shape
        return self.net(x.reshape(B, N, L * F)).squeeze(-1)


class GRUBaseline(nn.Module):
    """Per-stock 15-day GRU temporal encoder."""
    def __init__(self, n_features: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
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
        last = out[:, -1, :]
        return self.head(last).reshape(B, N)


class GRUCrossStockAttn(nn.Module):
    """Temporal GRU followed by Cross-Stock Transformer block across the 308 stocks."""
    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 64,
        n_heads: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        # Cross-stock self-attention layer (models sector co-movement & relative strength on day t)
        self.cs_attn = nn.TransformerEncoderLayer(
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
        h_in = self.in_proj(x.reshape(B * N, L, F))
        out, _ = self.gru(h_in)
        temporal_repr = out[:, -1, :].reshape(B, N, -1)  # [B, N, D]
        cs_repr = self.cs_attn(temporal_repr)            # [B, N, D]
        fused = torch.cat([temporal_repr, cs_repr - temporal_repr], dim=-1)
        return self.head(fused).squeeze(-1)              # [B, N]


@torch.no_grad()
def predict_split(
    model: nn.Module,
    data: Dict[str, object],
    split: str,
    device: torch.device,
    batch_days: int = 16,
) -> pd.DataFrame:
    model.eval()
    indices = data["split_indices"][split]
    dates = data["dates"]
    tickers = data["tickers"]

    rows = []
    for i in range(0, len(indices), batch_days):
        batch_idx = indices[i : i + batch_days]
        x, y, m = gather_batch(data, batch_idx, device)
        pred = model(x).cpu().numpy()
        y_np = y.cpu().numpy()
        m_np = m.cpu().numpy()

        for b_pos, day_t in enumerate(batch_idx):
            valid_mask = m_np[b_pos] > 0.5
            dt = dates[day_t]
            p_v = pred[b_pos][valid_mask]
            y_v = y_np[b_pos][valid_mask]
            for pv, yv in zip(p_v, y_v):
                rows.append((dt, float(pv), float(yv)))

    return pd.DataFrame(rows, columns=["date", "pred", "target"])


def train_and_evaluate(
    name: str,
    model: nn.Module,
    data: Dict[str, object],
    loss_type: str,
    device: torch.device,
    epochs: int = 35,
    batch_days: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    calibrate_mse: bool = False,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, pd.DataFrame]]:
    set_seed(RANDOM_SEED)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_idx = list(data["split_indices"]["train"])
    best_val_ic = -1e9
    best_state = None
    patience = 8
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_idx)
        for i in range(0, len(train_idx), batch_days):
            batch_idx = train_idx[i : i + batch_days]
            x, y, m = gather_batch(data, batch_idx, device)

            optimizer.zero_grad()
            pred = model(x)
            if loss_type == "mse":
                loss = masked_mse_loss(pred, y, m)
            elif loss_type == "pairwise":
                loss = pairwise_ranking_loss(pred, y, m, temp=1.0)
            elif loss_type == "ic":
                loss = cross_sectional_ic_loss(pred, y, m)
            elif loss_type == "ic_mse":
                loss = combined_ic_mse_loss(pred, y, m, mse_weight=50.0)
            else:
                raise ValueError(f"Unknown loss_type: {loss_type}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        # Early stopping on Validation Rank-IC (or -MSE for pure MSE baseline? We track Val Rank-IC for ranking models, Val MSE for MSE)
        val_df = predict_split(model, data, "val", device)
        val_m, _ = compute_daily_metrics(val_df)
        score = -val_m["mse"] if loss_type == "mse" else val_m["mean_rank_ic"]
        if score > best_val_ic:
            best_val_ic = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Optional affine calibration fit strictly on Train (so ranking models also have calibrated MSE)
    a, b = 1.0, 0.0
    if calibrate_mse:
        tr_df = predict_split(model, data, "train", device)
        p = tr_df["pred"].to_numpy()
        y = tr_df["target"].to_numpy()
        var = np.var(p)
        if var > 1e-12:
            a = float(np.cov(p, y, ddof=0)[0, 1] / var)
            b = float(np.mean(y) - a * np.mean(p))

    summaries: Dict[str, Dict[str, float]] = {}
    dailies: Dict[str, pd.DataFrame] = {}
    for split in SPLIT_NAMES:
        df_s = predict_split(model, data, split, device)
        if calibrate_mse:
            df_s["pred"] = a * df_s["pred"] + b
        m, daily = compute_daily_metrics(df_s)
        summaries[split] = m
        dailies[split] = daily
        print(format_metrics_line(name, split, m), flush=True)

    return summaries, dailies


def plot_daily_ic(dailies: Dict[str, pd.DataFrame], title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharey=True)
    colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}
    for ax, split in zip(axes, SPLIT_NAMES):
        d = dailies[split].copy()
        d["roll20"] = d["rank_ic"].rolling(20, min_periods=5).mean()
        mean_ic = d["rank_ic"].mean()
        ax.plot(d["date"], d["rank_ic"], alpha=0.28, linewidth=0.8, color=colors[split], label="Daily Rank-IC")
        ax.plot(d["date"], d["roll20"], linewidth=1.8, color=colors[split], label="20d Rolling Mean")
        ax.axhline(mean_ic, linestyle="--", linewidth=1.2, color=colors[split], label=f"Mean = {mean_ic:+.4f}")
        ax.axhline(0.0, color="black", linewidth=0.7, alpha=0.6)
        ax.set_title(f"{title} | {split.upper()} | Mean Rank-IC = {mean_ic:+.4f} ({len(d)} days)")
        ax.set_ylabel("Daily Rank-IC")
        ax.legend(loc="upper right", fontsize=8, ncol=3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Using PyTorch device: {device}")

    prices = load_prices()
    df, _, _ = build_feature_panel(prices, use_news_cache=True)

    all_seq_cols = PRICE_DAILY_COLS + NEWS_DAILY_COLS
    data_all = build_daily_tensors(df, all_seq_cols, lookback=LOOKBACK_DAYS)
    data_price = build_daily_tensors(df, PRICE_DAILY_COLS, lookback=LOOKBACK_DAYS)

    F_all = len(all_seq_cols)
    F_price = len(PRICE_DAILY_COLS)
    print(f"Sequence tensor: Price={F_price}ch, Price+News={F_all}ch, Lookback={LOOKBACK_DAYS}d")
    print(
        f"Evaluated trading days: Train={len(data_all['split_indices']['train'])}, "
        f"Val={len(data_all['split_indices']['val'])}, Test={len(data_all['split_indices']['test'])}"
    )
    print("=" * 110)

    results: Dict[str, Dict[str, Dict[str, float]]] = {}

    # 1. Naive MLP + MSE (Slide 6 reproduction)
    results["MLP_MSE"], _ = train_and_evaluate(
        "MLP_MSE",
        NaiveMLP(LOOKBACK_DAYS * F_all, hidden_dim=128, dropout=0.2),
        data_all,
        loss_type="mse",
        device=device,
        epochs=25,
        batch_days=32,
        lr=1.5e-3,
    )
    print("-" * 110, flush=True)

    # 2. MLP + Pairwise Ranking Loss (Slide 8 reproduction)
    results["MLP_PairwiseRank"], _ = train_and_evaluate(
        "MLP_PairwiseRank",
        NaiveMLP(LOOKBACK_DAYS * F_all, hidden_dim=128, dropout=0.2),
        data_all,
        loss_type="pairwise",
        device=device,
        epochs=25,
        batch_days=32,
        lr=1.5e-3,
        calibrate_mse=True,
    )
    print("-" * 110, flush=True)

    # 3. GRU + MSE vs GRU + IC+MSE
    results["GRU_MSE"], _ = train_and_evaluate(
        "GRU_MSE",
        GRUBaseline(F_all, hidden_dim=48, num_layers=1, dropout=0.2),
        data_all,
        loss_type="mse",
        device=device,
        epochs=25,
        batch_days=32,
        lr=1.5e-3,
    )
    results["GRU_IC_MSE"], dailies_gru = train_and_evaluate(
        "GRU_IC_MSE",
        GRUBaseline(F_all, hidden_dim=48, num_layers=1, dropout=0.2),
        data_all,
        loss_type="ic_mse",
        device=device,
        epochs=25,
        batch_days=32,
        lr=1.5e-3,
        calibrate_mse=True,
    )
    print("-" * 110, flush=True)

    # 4. GRU + Cross-Stock Attention (Price+News vs Price-Only ablation)
    results["GRU_CSAttn_PriceOnly"], _ = train_and_evaluate(
        "GRU_CSAttn_PriceOnly",
        GRUCrossStockAttn(F_price, hidden_dim=48, n_heads=4, dropout=0.25),
        data_price,
        loss_type="ic_mse",
        device=device,
        epochs=25,
        batch_days=32,
        lr=1.2e-3,
        calibrate_mse=True,
    )
    results["GRU_CSAttn_PriceNews"], dailies_cs = train_and_evaluate(
        "GRU_CSAttn_PriceNews",
        GRUCrossStockAttn(F_all, hidden_dim=48, n_heads=4, dropout=0.25),
        data_all,
        loss_type="ic_mse",
        device=device,
        epochs=25,
        batch_days=32,
        lr=1.2e-3,
        calibrate_mse=True,
    )
    print("=" * 110, flush=True)

    with open(RESULTS_DIR / "baseline_nn_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    plot_daily_ic(dailies_cs, "GRU_CSAttn_PriceNews (IC+MSE)", RESULTS_DIR / "gru_csattn_daily_ic.png")
    print(f"\nSaved NN baseline results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
