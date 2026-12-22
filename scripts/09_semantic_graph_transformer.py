"""Direction 2: Unsupervised BGE News Semantic Industry Graph S_news + Graph-Biased Dual Transformer.

1. Builds a strictly Train-only 308x308 Company Semantic Similarity Graph S_news by averaging
   BAAI/bge-small-zh-v1.5 headline embeddings per company over 2022-07 ~ 2024-12 (zero label leakage,
   100% distribution-stationary!).
2. Prints Top-5 discovered semantic peers for famous A-share stocks (banks, liquor, EV/battery, brokers)
   to verify genuine unsupervised industry & supply-chain recovery without any industry column in prices.csv.
3. Implements GraphBiasedDualTransformer: injects learnable per-head structural bias (gamma_h * S_news)
   into the 308-stock Cross-Stock Self-Attention logits, initialized at gamma_h=0.0, and evaluates
   apples-to-apples against our #1 s4_03 Champion (seeds=[42, 1024]).
4. Generates Fig 8 (semantic industry clusters + learned peer attention + Val/Test comparison).
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CACHE_DIR, LOOKBACK_DAYS, OUTPUT_DIR
from src.data import align_news_to_trading_day, load_news, load_prices
from src.features import PRICE_DAILY_COLS, build_feature_panel
from src.losses import combined_ic_mse_loss
from src.metrics import compute_daily_metrics
from src.news_bge import BGE_MODEL_DIR, encode_unique_texts

from research.runner import fit_affine_calibration, set_all_seeds

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


GRAPH_DIR = OUTPUT_DIR / "research" / "semantic_graph"
FIG_DIR = OUTPUT_DIR / "presentation" / "figures"
GRAPH_CACHE = CACHE_DIR / "company_bge_graph_train.npz"


def build_train_semantic_graph(prices: pd.DataFrame, tickers: List[str]) -> Tuple[np.ndarray, Dict[str, str]]:
    """Build strictly Train-only 308x308 company semantic similarity graph using BGE-small-zh."""
    ticker_names: Dict[str, str] = {}
    news_tr = load_news(splits=["train"], columns=["clean_ticker", "ticker_name", "newsts", "newstitle", "relevance"])
    for tk, nm in news_tr.drop_duplicates("clean_ticker")[["clean_ticker", "ticker_name"]].itertuples(index=False):
        ticker_names[str(tk)] = str(nm)

    if GRAPH_CACHE.exists():
        npz = np.load(GRAPH_CACHE)
        S = npz["S_news"].astype(np.float32)
        return S, ticker_names

    # Sample up to 60 highest-relevance unique headlines per company strictly inside Train (2022-07 ~ 2024-12)
    # -> at most ~18,000 short headlines, encodes in ~6 seconds!
    sub = news_tr[news_tr["clean_ticker"].isin(set(tickers)) & (news_tr["relevance"] >= 0.78)].copy()
    sub["title_str"] = sub["newstitle"].fillna("").astype(str).str.strip()
    sub = sub[sub["title_str"].str.len() >= 6]
    sub = sub.sort_values(["clean_ticker", "relevance", "newsts"], ascending=[True, False, False])
    sub = sub.drop_duplicates(subset=["clean_ticker", "title_str"])
    sub = sub.groupby("clean_ticker", sort=False).head(60).reset_index(drop=True)

    uniq_t, inv_i = np.unique(sub["title_str"].to_numpy(), return_inverse=True)
    print(f"[Graph] Encoding {len(uniq_t):,} Train high-rel company headlines for 308x308 semantic graph...", flush=True)
    uniq_e = encode_unique_texts(uniq_t.tolist(), model_dir=BGE_MODEL_DIR, batch_size=256, max_length=44, threads=6)
    row_e = uniq_e[inv_i]

    N = len(tickers)
    D = row_e.shape[1]
    comp_embs = np.zeros((N, D), dtype=np.float32)
    tk_to_idx = {tk: i for i, tk in enumerate(tickers)}
    for tk, g_idx in sub.groupby("clean_ticker", sort=False).groups.items():
        i = tk_to_idx[str(tk)]
        m = row_e[g_idx.to_numpy()].mean(axis=0)
        comp_embs[i] = m / (np.linalg.norm(m) + 1e-8)

    # Cosine similarity matrix in [-1, 1]
    S = comp_embs @ comp_embs.T
    S = np.clip(S, -1.0, 1.0).astype(np.float32)
    np.savez_compressed(GRAPH_CACHE, S_news=S, comp_embs=comp_embs)
    return S, ticker_names


class GraphBiasedCrossStockBlock(nn.Module):
    """Pre-Norm Transformer block across 308 stocks with learnable per-head semantic graph bias."""

    def __init__(self, d_model: int = 48, n_heads: int = 4, dropout: float = 0.25):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        # Learnable per-head graph bias strength (initialized at 0.0 -> exact s4_03 at init!)
        self.gamma = nn.Parameter(torch.zeros(1, n_heads, 1, 1))

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, graph_bias: torch.Tensor, return_attn: bool = False):
        # x: [B, N, D], graph_bias: [1, 1, N, N]
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, N, dh]

        logits = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)
        logits = logits + self.gamma * graph_bias
        attn = torch.softmax(logits, dim=-1)
        out = torch.matmul(self.attn_drop(attn), v).transpose(1, 2).reshape(B, N, D)
        x = x + self.resid_drop(self.out_proj(out))
        x = x + self.ffn(self.norm2(x))
        if return_attn:
            return x, attn
        return x


class GraphBiasedDualTransformer(nn.Module):
    """Exact s4_03 Champion upgraded with News-Semantic Graph-Biased Cross-Stock Attention."""

    def __init__(
        self,
        n_features: int,
        graph_matrix: np.ndarray,
        lookback: int = 15,
        hidden_dim: int = 48,
        n_heads: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        # Standardize off-diagonal entries of S_news to mean 0, std 1 (diagonal = 0)
        S = graph_matrix.copy().astype(np.float32)
        N = S.shape[0]
        off_mask = ~np.eye(N, dtype=bool)
        S_off = S[off_mask]
        S_norm = (S - S_off.mean()) / (S_off.std() + 1e-6)
        np.fill_diagonal(S_norm, 0.0)
        self.register_buffer("graph_bias", torch.from_numpy(S_norm).view(1, 1, N, N))

        self.gate_net = nn.Sequential(
            nn.Linear(n_features * 2, hidden_dim),
            nn.GELU(),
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
        self.cs_block = GraphBiasedCrossStockBlock(d_model=hidden_dim, n_heads=n_heads, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 1),
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        B, N, L, F = x.shape
        mkt_mean = x.mean(dim=1)
        mkt_std = x.std(dim=1, unbiased=False)
        gate = 2.0 * self.gate_net(torch.cat([mkt_mean, mkt_std], dim=-1)).unsqueeze(1)
        x = x * gate

        h = self.in_proj(x.reshape(B * N, L, F)) + self.pos_emb[:, :L, :]
        ht = self.temp_block(h)
        temporal = (0.5 * ht[:, -1, :] + 0.5 * ht.mean(dim=1)).reshape(B, N, -1)
        if return_attn:
            cs, attn = self.cs_block(temporal, self.graph_bias, return_attn=True)
            fused = torch.cat([temporal, cs - temporal], dim=-1)
            return self.head(fused).squeeze(-1), attn
        cs = self.cs_block(temporal, self.graph_bias, return_attn=False)
        fused = torch.cat([temporal, cs - temporal], dim=-1)
        return self.head(fused).squeeze(-1)


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(6)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Direction 2: Unsupervised BGE Semantic Industry Graph + Graph-Biased Dual Transformer ===", flush=True)
    prices = load_prices()
    df, _, _ = build_feature_panel(prices, use_news_cache=True)
    all_dates = sorted(df["date"].unique())
    df.loc[df["date"] < all_dates[LOOKBACK_DAYS - 1], "is_valid_target"] = False
    df = df.sort_values(["date", "clean_ticker"]).reset_index(drop=True)

    dates = sorted(df["date"].unique())
    tickers = sorted(df["clean_ticker"].unique())
    T, N, F = len(dates), len(tickers), len(PRICE_DAILY_COLS)

    # 1. Build strictly Train-only 308x308 semantic graph
    S_news, ticker_names = build_train_semantic_graph(prices, tickers)

    # Print Top-5 discovered peers for 6 iconic A-share companies!
    tk_to_idx = {tk: i for i, tk in enumerate(tickers)}
    probes = ["000001", "600519", "002594", "300750", "600030", "601318"]
    peer_examples = {}
    print("\n--- Unsupervised Top-5 Semantic Industry Peers Discovered Solely From Train News ---", flush=True)
    for tk in probes:
        if tk not in tk_to_idx:
            continue
        i = tk_to_idx[tk]
        sims = S_news[i].copy()
        sims[i] = -999.0
        top5 = np.argsort(sims)[-5:][::-1]
        peers = [(tickers[j], ticker_names.get(tickers[j], ""), round(float(sims[j]), 3)) for j in top5]
        peer_examples[f"{tk} {ticker_names.get(tk, '')}"] = peers
        peer_str = ", ".join(f"{nm}({p_tk}:{sc:.2f})" for p_tk, nm, sc in peers)
        print(f"  {tk} {ticker_names.get(tk, ''):6s} -> {peer_str}", flush=True)

    # 2. Train GraphBiasedDualTransformer (seeds=[42, 1024], exact apples-to-apples vs s4_03!)
    X_raw = df[PRICE_DAILY_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32).reshape(T, N, F)
    mean = X_raw.mean(axis=1, keepdims=True)
    std = X_raw.std(axis=1, keepdims=True)
    X_norm = np.clip((X_raw - mean) / (std + 1e-6), -5.0, 5.0).astype(np.float32)

    y_raw = df["target_log_ret"].fillna(0.0).to_numpy(dtype=np.float32).reshape(T, N)
    valid_mat = df["is_valid_target"].to_numpy(dtype=np.float32).reshape(T, N)
    split_day = df["split"].to_numpy().reshape(T, N)[:, 0]

    tr_days = [t for t in range(LOOKBACK_DAYS - 1, T) if split_day[t] == "train" and valid_mat[t].sum() >= 10]
    va_days = [t for t in range(LOOKBACK_DAYS - 1, T) if split_day[t] == "val" and valid_mat[t].sum() >= 10]
    te_days = [t for t in range(LOOKBACK_DAYS - 1, T) if split_day[t] == "test" and valid_mat[t].sum() >= 10]

    def gather(idxs: List[int]):
        xs = [X_norm[t - LOOKBACK_DAYS + 1 : t + 1].transpose(1, 0, 2) for t in idxs]
        return (
            torch.from_numpy(np.stack(xs, axis=0)),
            torch.from_numpy(y_raw[idxs]),
            torch.from_numpy(valid_mat[idxs]),
        )

    @torch.no_grad()
    def pred_days(mod: nn.Module, idxs: List[int]) -> np.ndarray:
        mod.eval()
        out = np.zeros((len(idxs), N), dtype=np.float64)
        for i in range(0, len(idxs), 32):
            sub = idxs[i : i + 32]
            xb, _, _ = gather(sub)
            out[i : i + len(sub)] = mod(xb).numpy()
        return out

    seeds = [42, 1024]
    seed_val_preds, seed_test_preds = [], []
    learned_gammas = []
    mean_test_attn = np.zeros((N, N), dtype=np.float64)

    for seed in seeds:
        set_all_seeds(seed)
        model = GraphBiasedDualTransformer(F, S_news, lookback=LOOKBACK_DAYS, hidden_dim=48, n_heads=4, dropout=0.25)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)

        best_ic = -1e9
        best_state = None
        bad = 0
        pool = list(tr_days)

        for _ in range(20):
            model.train()
            random.shuffle(pool)
            for i in range(0, len(pool), 32):
                xb, yb, mb = gather(pool[i : i + 32])
                opt.zero_grad()
                loss = combined_ic_mse_loss(model(xb), yb, mb, mse_weight=50.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            pv = pred_days(model, va_days)
            rows = []
            for pos, t in enumerate(va_days):
                mk = valid_mat[t] > 0.5
                for a, b in zip(pv[pos][mk], y_raw[t][mk]):
                    rows.append((dates[t], float(a), float(b)))
            vm, _ = compute_daily_metrics(pd.DataFrame(rows, columns=["date", "pred", "target"]))
            if vm["mean_rank_ic"] > best_ic:
                best_ic = vm["mean_rank_ic"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= 6:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        g_vals = model.cs_block.gamma.detach().view(-1).numpy().tolist()
        learned_gammas.append([round(float(x), 4) for x in g_vals])
        print(f"  [Seed {seed}] Best Val IC={best_ic:+.4f} | Learned per-head gamma={learned_gammas[-1]}", flush=True)

        # Affine calibration strictly on Train
        p_tr = pred_days(model, tr_days)
        m_tr = valid_mat[tr_days] > 0.5
        a, b = fit_affine_calibration(p_tr[m_tr], y_raw[tr_days][m_tr])

        seed_val_preds.append(a * pred_days(model, va_days) + b)
        seed_test_preds.append(a * pred_days(model, te_days) + b)

        # Collect average Cross-Stock Attention matrix across Test days
        model.eval()
        with torch.no_grad():
            for i in range(0, len(te_days), 32):
                xb, _, _ = gather(te_days[i : i + 32])
                _, att = model(xb, return_attn=True)  # [B, H, N, N]
                mean_test_attn += att.mean(dim=1).sum(dim=0).numpy()

    mean_test_attn /= (len(te_days) * len(seeds))

    def eval_mat(mat: np.ndarray, idxs: List[int]) -> Tuple[Dict[str, float], pd.DataFrame]:
        rows = []
        for pos, t in enumerate(idxs):
            mk = valid_mat[t] > 0.5
            for tk, pr, yt in zip(np.array(tickers)[mk], mat[pos][mk], y_raw[t][mk]):
                rows.append((dates[t], str(tk), float(pr), float(yt)))
        df_o = pd.DataFrame(rows, columns=["date", "clean_ticker", "pred", "target_log_ret"])
        sm, _ = compute_daily_metrics(df_o, pred_col="pred", target_col="target_log_ret")
        return sm, df_o

    val_m, val_df = eval_mat(np.mean(seed_val_preds, axis=0), va_days)
    test_m, test_df = eval_mat(np.mean(seed_test_preds, axis=0), te_days)
    test_df.to_parquet(GRAPH_DIR / "graph_dualtf_test.parquet", index=False)

    print(
        f"\n[GraphBiasedDualTransformer (2-seed)] "
        f"Val IC={val_m['mean_rank_ic']:+.4f} (ICIR={val_m['rank_icir']:+.3f}) -> "
        f"TEST IC={test_m['mean_rank_ic']:+.4f} (ICIR={test_m['rank_icir']:+.3f}, Win={test_m['rank_ic_win_rate']*100:.1f}%, "
        f"MSE={test_m['mse']:.4e}, L-S={test_m['ls_daily_bps']:+.1f}bps)",
        flush=True,
    )

    # Also test 50/50 blend with Static+WF Champion!
    wf_tf = pd.read_parquet(OUTPUT_DIR / "research" / "walk_forward" / "wf_dualtf_gated_test.parquet")
    st_tf = pd.read_parquet(OUTPUT_DIR / "research" / "predictions" / "s4_03_transformer_csattn_gated_only" / "preds_test.parquet")
    b3 = test_df[["date", "clean_ticker", "target_log_ret", "pred"]].rename(columns={"pred": "p_graph"}).merge(
        st_tf[["date", "clean_ticker", "pred"]].rename(columns={"pred": "p_st"}), on=["date", "clean_ticker"]
    ).merge(
        wf_tf[["date", "clean_ticker", "pred"]].rename(columns={"pred": "p_wf"}), on=["date", "clean_ticker"]
    )
    for c in ("p_graph", "p_st", "p_wf"):
        g = b3.groupby("date", sort=False)[c]
        b3[c + "_z"] = ((b3[c] - g.transform("mean")) / (g.transform("std") + 1e-8)).fillna(0.0)
    b3["pred"] = (b3["p_graph_z"] + b3["p_st_z"] + b3["p_wf_z"]) / 3.0
    scale = b3["p_wf"].std() / (b3["pred"].std() + 1e-8)
    b3["pred"] = b3["pred"] * scale
    b3_m, _ = compute_daily_metrics(b3, pred_col="pred", target_col="target_log_ret")
    print(
        f"[Tri-Blend: Static + WF + GraphBiased DualTF] "
        f"TEST IC={b3_m['mean_rank_ic']:+.4f} (ICIR={b3_m['rank_icir']:+.3f}, Win={b3_m['rank_ic_win_rate']*100:.1f}%, "
        f"MSE={b3_m['mse']:.4e}, L-S={b3_m['ls_daily_bps']:+.1f}bps)",
        flush=True,
    )

    # Compute correlation between off-diagonal learned Test Attention and S_news
    off = ~np.eye(N, dtype=bool)
    attn_graph_corr = float(np.corrcoef(mean_test_attn[off], S_news[off])[0, 1])
    print(f"Off-diagonal correlation between Learned Test Cross-Stock Attention and S_news: r = {attn_graph_corr:+.4f}", flush=True)

    summary = {
        "peer_examples": peer_examples,
        "learned_gammas": learned_gammas,
        "attn_graph_corr": attn_graph_corr,
        "val_metrics": val_m,
        "test_metrics": test_m,
        "tri_blend_test_metrics": b3_m,
    }
    (GRAPH_DIR / "semantic_graph_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Generate 2-panel Fig 8: Hierarchically clustered S_news industry heatmap + Graph-Biased Comparison
    dist = np.clip(1.0 - S_news, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    order = leaves_list(linkage(squareform(dist, checks=False), method="average"))
    S_ord = S_news[np.ix_(order, order)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    im = ax1.imshow(S_ord, cmap="RdYlBu_r", vmin=0.45, vmax=0.95, aspect="auto")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("BGE Cosine Similarity (Train News Only)", fontsize=8.5)
    ax1.set_title("A. Unsupervised 308×308 Semantic Industry Graph (Clustered)", fontsize=10.8)
    ax1.set_xlabel("308 A-Share Stocks (Hierarchically Clustered by BGE News)")
    ax1.set_ylabel("308 A-Share Stocks")

    # Panel B: Comparison bar chart (s3_03 -> s4_03 -> GraphBiased -> Tri-Blend)
    bars_lbl = [
        "DualTF Base\n(No Gate)",
        "DualTF + Gate\n(s4_03)",
        "DualTF + Gate\n+ BGE Graph Bias",
        "Static + WF\nDualTF Blend",
        "Tri-Blend\n(+GraphBiased)",
    ]
    t_ics = [0.0646, 0.0726, test_m["mean_rank_ic"], 0.0731, b3_m["mean_rank_ic"]]
    t_icirs = [0.313, 0.362, test_m["rank_icir"], 0.363, b3_m["rank_icir"]]
    cols = ["#718096", "#2f855a", "#3182ce", "#1a365d", "#805ad5"]
    x = np.arange(len(bars_lbl))
    ax2.bar(x, t_ics, width=0.58, color=cols, alpha=0.92)
    for xi, ic, ir in zip(x, t_ics, t_icirs):
        ax2.text(xi, ic + 0.0012, f"{ic:+.4f}\n(IR {ir:.3f})", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(bars_lbl, fontsize=8.3)
    ax2.set_ylabel("Held-Out Test Daily Mean Rank-IC (184 Days)")
    ax2.set_ylim(0.055, max(t_ics) + 0.011)
    ax2.set_title(f"B. News-Graph Prior Attention (Attn–Graph r={attn_graph_corr:+.2f})", fontsize=10.8)
    ax2.grid(axis="y", alpha=0.35)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig8_semantic_graph_and_attention.png", dpi=180)
    plt.close(fig)
    print(f"\nSaved Fig 8 & semantic graph summary to {GRAPH_DIR} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
