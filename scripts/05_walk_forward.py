"""Frontier 1: Strictly Causal Walk-Forward Quarterly Retraining vs Static Training.

Tests whether quarterly expanding-window retraining (absorbing 2025 Q1/Q2/Q3 market data
strictly causally before predicting Q1/Q2/Q3 of Test) alleviates 2022->2026 regime drift
and improves Test Rank-IC, ICIR, and late-period (Q3: 2025-11 ~ 2026-01) stability.

Strict Causal Protocol (Zero Leakage):
  Test period (184 valid target days: 2025-05-06 ~ 2026-01-29) is split into 3 calendar quarters:
    - Q1 (2025-05 ~ 2025-07): Expand Train up to 2025-02, Early-Stop Val = 2025-03 ~ 2025-04
    - Q2 (2025-08 ~ 2025-10): Expand Train up to 2025-05, Early-Stop Val = 2025-06 ~ 2025-07
    - Q3 (2025-11 ~ 2026-01): Expand Train up to 2025-08, Early-Stop Val = 2025-09 ~ 2025-10
  For every fold, targets are purged at the fold boundary (no label C_{t+1}/C_t crosses into Val/Test),
  and all scalers & affine MSE calibrators are re-fit strictly inside each fold's expanding Train set.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import LOOKBACK_DAYS, OUTPUT_DIR, TIMEZONE
from src.data import load_prices
from src.features import PRICE_DAILY_COLS, build_feature_panel
from src.losses import combined_ic_mse_loss
from src.metrics import compute_daily_metrics

from research.models_nn import build_nn_model
from research.runner import fit_affine_calibration, make_target_series, set_all_seeds

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


WF_DIR = OUTPUT_DIR / "research" / "walk_forward"

# Strictly causal quarterly expanding folds covering the full 184-day Test period
QUARTER_FOLDS = [
    {
        "name": "Q1_2025May_Jul",
        "train_end": "2025-02-28",
        "val_start": "2025-03-01",
        "val_end": "2025-04-30",
        "test_start": "2025-05-01",
        "test_end": "2025-07-31",
    },
    {
        "name": "Q2_2025Aug_Oct",
        "train_end": "2025-05-31",
        "val_start": "2025-06-01",
        "val_end": "2025-07-31",
        "test_start": "2025-08-01",
        "test_end": "2025-10-31",
    },
    {
        "name": "Q3_2025Nov_2026Jan",
        "train_end": "2025-08-31",
        "val_start": "2025-09-01",
        "val_end": "2025-10-31",
        "test_start": "2025-11-01",
        "test_end": "2026-02-28",
    },
]


def build_continuous_panel() -> Tuple[pd.DataFrame, List[str]]:
    """Load prices across all splits and compute strictly causal next-day log returns.

    Note: for Walk-Forward folds inside 2025, consecutive trading days across Train->Val->Test
    have exact next-day log returns computed from close_{t+1}/close_t, and fold-boundary days
    are explicitly purged so no training/val label ever peeks into the next window.
    """
    prices = load_prices()
    df, price_feats, _ = build_feature_panel(prices, use_news_cache=True)
    df = df.sort_values(["clean_ticker", "date"]).reset_index(drop=True)

    # Recompute continuous next-day target for expanding historical folds (purged at boundaries below!)
    g = df.groupby("clean_ticker", sort=False)
    next_c = g["close"].shift(-1)
    next_tr = g["istrade"].shift(-1)
    df["wf_target_log_ret"] = np.log(next_c / df["close"])
    df["wf_valid"] = (
        (df["istrade"] == 1.0)
        & (next_tr == 1.0)
        & df["wf_target_log_ret"].notna()
        & np.isfinite(df["wf_target_log_ret"])
    )
    # Enforce 15-day warmup at global start
    all_dates = sorted(df["date"].unique())
    df.loc[df["date"] < all_dates[LOOKBACK_DAYS - 1], "wf_valid"] = False

    # Keep exact official test valid mask (`is_valid_target` on split == 'test') for apples-to-apples comparison
    df = df.sort_values(["date", "clean_ticker"]).reset_index(drop=True)
    return df, price_feats


def make_fold_masks(df: pd.DataFrame, fold: Dict[str, str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal & 1-day-purged (train, val, test) boolean masks for a fold."""
    d_str = df["date"].dt.strftime("%Y-%m-%d")
    tr_raw = (d_str <= fold["train_end"]) & df["wf_valid"]
    va_raw = (d_str >= fold["val_start"]) & (d_str <= fold["val_end"]) & df["wf_valid"]
    te_mask = (d_str >= fold["test_start"]) & (d_str <= fold["test_end"]) & (df["split"] == "test") & df["is_valid_target"]

    # Purge the very last trading day of train and val so C_{t+1} never crosses boundary
    tr_dates = sorted(df.loc[d_str <= fold["train_end"], "date"].unique())
    va_dates = sorted(df.loc[d_str.between(fold["val_start"],fold["val_end"]), "date"].unique())
    if tr_dates:
        tr_raw = tr_raw & (df["date"] < tr_dates[-1])
    if va_dates:
        va_raw = va_raw & (df["date"] < va_dates[-1])

    # Hard causal assertion
    assert df.loc[tr_raw, "date"].max() < df.loc[va_raw, "date"].min()
    assert df.loc[va_raw, "date"].max() < df.loc[d_str >= fold["test_start"], "date"].min()
    return tr_raw.to_numpy(), va_raw.to_numpy(), te_mask.to_numpy()


def run_wf_ridge(df: pd.DataFrame, price_feats: List[str], static_only: bool = False) -> pd.DataFrame:
    X_all = df[price_feats].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    grp = df.groupby("date", sort=False)["wf_target_log_ret"]
    y_csrank = ((grp.rank(pct=True) - 0.5) * 2.0).fillna(0.0).to_numpy(dtype=np.float64)
    y_raw = df["wf_target_log_ret"].fillna(0.0).to_numpy(dtype=np.float64)

    out_parts = []
    if static_only:
        tr_mask = ((df["split"] == "train") & df["is_valid_target"]).to_numpy()
        te_mask = ((df["split"] == "test") & df["is_valid_target"]).to_numpy()
        sc = StandardScaler().fit(X_all[tr_mask])
        Xs = np.clip(sc.transform(X_all), -5.0, 5.0)
        m = Ridge(alpha=5000.0, random_state=42).fit(Xs[tr_mask], y_csrank[tr_mask])
        p = m.predict(Xs)
        a, b = fit_affine_calibration(p[tr_mask], y_raw[tr_mask])
        sub = df.loc[te_mask, ["date", "clean_ticker", "target_log_ret"]].copy()
        sub["pred"] = a * p[te_mask] + b
        return sub

    for fold in QUARTER_FOLDS:
        tr_m, va_m, te_m = make_fold_masks(df, fold)
        # For linear Ridge (no early stopping), fit on train + val strictly before test_start
        fit_m = tr_m | va_m
        sc = StandardScaler().fit(X_all[fit_m])
        Xs = np.clip(sc.transform(X_all), -5.0, 5.0)
        m = Ridge(alpha=5000.0, random_state=42).fit(Xs[fit_m], y_csrank[fit_m])
        p = m.predict(Xs)
        a, b = fit_affine_calibration(p[fit_m], y_raw[fit_m])
        sub = df.loc[te_m, ["date", "clean_ticker", "target_log_ret"]].copy()
        sub["pred"] = a * p[te_m] + b
        sub["quarter"] = fold["name"]
        out_parts.append(sub)
    return pd.concat(out_parts, ignore_index=True)


def run_wf_lgbm(df: pd.DataFrame, price_feats: List[str], seeds: List[int]) -> pd.DataFrame:
    X_all = df[price_feats].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    grp = df.groupby("date", sort=False)["wf_target_log_ret"]
    y_csrank = ((grp.rank(pct=True) - 0.5) * 2.0).fillna(0.0).to_numpy(dtype=np.float64)
    y_raw = df["wf_target_log_ret"].fillna(0.0).to_numpy(dtype=np.float64)

    out_parts = []
    for fold in QUARTER_FOLDS:
        tr_m, va_m, te_m = make_fold_masks(df, fold)
        seed_preds = []
        for seed in seeds:
            model = lgb.LGBMRegressor(
                n_estimators=1000,
                learning_rate=0.02,
                num_leaves=15,
                max_depth=4,
                min_child_samples=250,
                subsample=0.7,
                subsample_freq=1,
                colsample_bytree=0.65,
                reg_alpha=8.0,
                reg_lambda=30.0,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(
                X_all.loc[tr_m],
                y_csrank[tr_m],
                eval_set=[(X_all.loc[va_m], y_csrank[va_m])],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
            p_tr = model.predict(X_all.loc[tr_m])
            p_te = model.predict(X_all.loc[te_m])
            a, b = fit_affine_calibration(p_tr, y_raw[tr_m])
            seed_preds.append(a * p_te + b)

        sub = df.loc[te_m, ["date", "clean_ticker", "target_log_ret"]].copy()
        sub["pred"] = np.mean(seed_preds, axis=0)
        sub["quarter"] = fold["name"]
        out_parts.append(sub)
    return pd.concat(out_parts, ignore_index=True)


def run_wf_dual_transformer(
    df: pd.DataFrame,
    seeds: List[int],
    epochs: int = 20,
    patience: int = 6,
    full_output: Path | None = None,
) -> pd.DataFrame:
    """Walk-Forward Quarterly Retraining of our #1 Champion `s4_03` (Market-Gated Dual Transformer)."""
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    dates = sorted(df["date"].unique())
    tickers = sorted(df["clean_ticker"].unique())
    T, N, F = len(dates), len(tickers), len(PRICE_DAILY_COLS)
    date_to_idx = {d: i for i, d in enumerate(dates)}

    X_raw = df[PRICE_DAILY_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32).reshape(T, N, F)
    mean = X_raw.mean(axis=1, keepdims=True)
    std = X_raw.std(axis=1, keepdims=True)
    X_norm = np.clip((X_raw - mean) / (std + 1e-6), -5.0, 5.0).astype(np.float32)

    y_mat = df["wf_target_log_ret"].fillna(0.0).to_numpy(dtype=np.float32).reshape(T, N)
    valid_wf = df["wf_valid"].to_numpy(dtype=np.float32).reshape(T, N)
    valid_official = df["is_valid_target"].to_numpy(dtype=np.float32).reshape(T, N)

    def gather(day_idxs: List[int], valid_arr: np.ndarray):
        xs = [X_norm[t - LOOKBACK_DAYS + 1 : t + 1].transpose(1, 0, 2) for t in day_idxs]
        return (
            torch.from_numpy(np.stack(xs, axis=0)).to(device),
            torch.from_numpy(y_mat[day_idxs]).to(device),
            torch.from_numpy(valid_arr[day_idxs]).to(device),
        )

    @torch.no_grad()
    def pred_days(model: torch.nn.Module, day_idxs: List[int]) -> np.ndarray:
        model.eval()
        out = np.zeros((len(day_idxs), N), dtype=np.float64)
        for i in range(0, len(day_idxs), 32):
            sub_idx = day_idxs[i : i + 32]
            xb = torch.from_numpy(np.stack([X_norm[t-LOOKBACK_DAYS+1:t+1].transpose(1,0,2) for t in sub_idx])).to(device)
            out[i : i + len(sub_idx)] = model(xb).cpu().numpy()
        return out

    out_parts = []
    for fold in QUARTER_FOLDS:
        t0 = time.time()
        tr_m, va_m, te_m = make_fold_masks(df, fold)
        tr_days = [date_to_idx[d] for d in sorted(df.loc[tr_m, "date"].unique())]
        va_days = [date_to_idx[d] for d in sorted(df.loc[va_m, "date"].unique())]
        te_days = [i for i, d in enumerate(dates) if fold["test_start"] <= str(d.date()) <= fold["test_end"]]

        print(
            f"  [WF-Transformer {fold['name']}] train_days={len(tr_days)}, val_days={len(va_days)}, test_days={len(te_days)}",
            flush=True,
        )

        fold_seed_preds = []
        for seed in seeds:
            set_all_seeds(seed)
            model = build_nn_model(
                "transformer_csattn",
                F,
                LOOKBACK_DAYS,
                {"market_gate": True, "hidden_dim": 48, "n_heads": 4, "dropout": 0.25},
            ).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            best_ic = -1e9
            best_state = None
            bad = 0
            tr_pool = list(tr_days)

            for _ in range(epochs):
                model.train()
                random.shuffle(tr_pool)
                for i in range(0, len(tr_pool), 32):
                    b_idx = tr_pool[i : i + 32]
                    xb, yb, mb = gather(b_idx, valid_wf)
                    opt.zero_grad()
                    loss = combined_ic_mse_loss(model(xb), yb, mb, mse_weight=50.0)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                # Evaluate strictly on fold's causal Val window
                pv = pred_days(model, va_days)
                rows = []
                for pos, d_idx in enumerate(va_days):
                    vm_row = valid_wf[d_idx] > 0.5
                    for pr, yt in zip(pv[pos][vm_row], y_mat[d_idx][vm_row]):
                        rows.append((dates[d_idx], float(pr), float(yt)))
                vm, _ = compute_daily_metrics(pd.DataFrame(rows, columns=["date", "pred", "target"]))
                if vm["mean_rank_ic"] > best_ic:
                    best_ic = vm["mean_rank_ic"]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= patience:
                        break

            if best_state is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

            # Calibrate affine scale strictly on fold's Train window
            p_tr_mat = pred_days(model, tr_days)
            m_tr_mat = valid_wf[tr_days] > 0.5
            a, b = fit_affine_calibration(p_tr_mat[m_tr_mat], y_mat[tr_days][m_tr_mat])

            p_te_mat = a * pred_days(model, te_days) + b
            fold_seed_preds.append(p_te_mat)

        avg_te_mat = np.mean(fold_seed_preds, axis=0)
        if full_output is not None:
            full_output.mkdir(parents=True, exist_ok=True)
            panel = pd.MultiIndex.from_product([[dates[t] for t in te_days],tickers],
                                               names=["date","clean_ticker"]).to_frame(index=False)
            panel["pred"] = avg_te_mat.ravel()
            panel.to_parquet(full_output / (fold["name"] + ".parquet"), index=False)
        rows = []
        for pos, d_idx in enumerate(te_days):
            om = valid_official[d_idx] > 0.5
            for tk, pr, yt in zip(np.array(tickers)[om], avg_te_mat[pos][om], y_mat[d_idx][om]):
                rows.append((dates[d_idx], str(tk), float(yt), float(pr), fold["name"]))
        fold_df = pd.DataFrame(rows, columns=["date", "clean_ticker", "target_log_ret", "pred", "quarter"])
        fm, _ = compute_daily_metrics(fold_df, pred_col="pred", target_col="target_log_ret")
        print(
            f"    -> {fold['name']} finished in {time.time()-t0:.1f}s | "
            f"Quarter Test Rank-IC={fm['mean_rank_ic']:+.4f} (ICIR={fm['rank_icir']:+.3f}, MSE={fm['mse']:.4e})",
            flush=True,
        )
        out_parts.append(fold_df)

    return pd.concat(out_parts, ignore_index=True)


def summarize_by_quarter(pred_df: pd.DataFrame, label: str) -> Dict[str, Dict[str, float]]:
    d_str = pred_df["date"].dt.strftime("%Y-%m-%d")
    res: Dict[str, Dict[str, float]] = {}
    overall, _ = compute_daily_metrics(pred_df, pred_col="pred", target_col="target_log_ret")
    res["ALL_TEST"] = overall
    for fold in QUARTER_FOLDS:
        q_df = pred_df[(d_str >= fold["test_start"]) & (d_str <= fold["test_end"])]
        qm, _ = compute_daily_metrics(q_df, pred_col="pred", target_col="target_log_ret")
        res[fold["name"]] = qm
    print(
        f"[{label:30s}] ALL={overall['mean_rank_ic']:+.4f} (ICIR={overall['rank_icir']:+.3f}, Win={overall['rank_ic_win_rate']*100:.1f}%, MSE={overall['mse']:.4e}, L-S={overall['ls_daily_bps']:+.1f}bps) | "
        f"Q1={res['Q1_2025May_Jul']['mean_rank_ic']:+.4f} | Q2={res['Q2_2025Aug_Oct']['mean_rank_ic']:+.4f} | Q3={res['Q3_2025Nov_2026Jan']['mean_rank_ic']:+.4f}",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    WF_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Frontier 1: Walk-Forward Quarterly Retraining vs Static Baseline ===", flush=True)
    df, price_feats = build_continuous_panel()

    results = {}

    # Load Static Champions from saved Test predictions for exact apples-to-apples comparison
    preds_root = OUTPUT_DIR / "research" / "predictions"
    static_ridge = pd.read_parquet(preds_root / "s1_02_ridge_csrank_price" / "preds_test.parquet")
    static_lgbm = pd.read_parquet(preds_root / "s1_03_lgbm_csrank_3seed" / "preds_test.parquet")
    static_tf2 = pd.read_parquet(preds_root / "s4_03_transformer_csattn_gated_only" / "preds_test.parquet")
    static_tf5 = pd.read_parquet(preds_root / "s5_02_transformer_csattn_gated_5seed" / "preds_test.parquet")

    print("\n--- Static Models (Trained Once on 2022-07 ~ 2024-12) ---", flush=True)
    results["Static_Ridge_CSRank"] = summarize_by_quarter(static_ridge, "Static_Ridge_CSRank")
    results["Static_LGBM_CSRank"] = summarize_by_quarter(static_lgbm, "Static_LGBM_CSRank")
    results["Static_DualTF_Gated_2seed"] = summarize_by_quarter(static_tf2, "Static_DualTF_Gated_2seed")
    results["Static_DualTF_Gated_5seed"] = summarize_by_quarter(static_tf5, "Static_DualTF_Gated_5seed")

    print("\n--- Walk-Forward Quarterly Retraining (Strictly Causal Expanding Window) ---", flush=True)
    wf_ridge = run_wf_ridge(df, price_feats, static_only=False)
    wf_ridge.to_parquet(WF_DIR / "wf_ridge_test.parquet", index=False)
    results["WF_Ridge_CSRank"] = summarize_by_quarter(wf_ridge, "WF_Ridge_CSRank")

    wf_lgbm = run_wf_lgbm(df, price_feats, seeds=[42, 1024, 2026])
    wf_lgbm.to_parquet(WF_DIR / "wf_lgbm_test.parquet", index=False)
    results["WF_LGBM_CSRank"] = summarize_by_quarter(wf_lgbm, "WF_LGBM_CSRank")

    wf_tf = run_wf_dual_transformer(df, seeds=[42, 1024], epochs=20, patience=6, full_output=WF_DIR / "tf_full")
    wf_tf.to_parquet(WF_DIR / "wf_dualtf_gated_test.parquet", index=False)
    results["WF_DualTF_Gated_2seed"] = summarize_by_quarter(wf_tf, "WF_DualTF_Gated_2seed")

    # Blending is done on full score panels by script 11, before filtering.
    (WF_DIR / "walk_forward_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot Quarter-by-Quarter Static vs Walk-Forward Test Rank-IC
    quarters = [f["name"] for f in QUARTER_FOLDS]
    q_labels = ["Q1 (2025.05-07)", "Q2 (2025.08-10)", "Q3 (2025.11-26.01)", "Full Test (184d)"]
    keys = quarters + ["ALL_TEST"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    pairs = [
        ("Ridge CS-Rank", "Static_Ridge_CSRank", "WF_Ridge_CSRank"),
        ("LightGBM CS-Rank (3-seed)", "Static_LGBM_CSRank", "WF_LGBM_CSRank"),
        ("Market-Gated Dual Transformer", "Static_DualTF_Gated_2seed", "WF_DualTF_Gated_2seed"),
    ]
    x = np.arange(len(keys))
    w = 0.36
    for ax, (title, k_st, k_wf) in zip(axes, pairs):
        v_st = [results[k_st][k]["mean_rank_ic"] for k in keys]
        v_wf = [results[k_wf][k]["mean_rank_ic"] for k in keys]
        ax.bar(x - w / 2, v_st, width=w, label="Static (2022-24)", color="#4c78a8", alpha=0.88)
        ax.bar(x + w / 2, v_wf, width=w, label="Walk-Forward Quarterly", color="#e45756", alpha=0.90)
        for xi, vs, vw in zip(x, v_st, v_wf):
            ax.text(xi - w / 2, vs + 0.0015, f"{vs:.3f}", ha="center", va="bottom", fontsize=7.5)
            ax.text(xi + w / 2, vw + 0.0015, f"{vw:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(q_labels, rotation=18, fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper right")
    axes[0].set_ylabel("Held-Out Test Daily Mean Rank-IC")
    fig.suptitle("Static vs Strictly Causal Walk-Forward Quarterly Retraining Across Test Quarters", fontsize=12)
    plt.tight_layout()
    fig.savefig(WF_DIR / "walk_forward_comparison.png", dpi=160)
    plt.close(fig)
    print(f"\nSaved Walk-Forward results & plot to {WF_DIR}", flush=True)


if __name__ == "__main__":
    main()
