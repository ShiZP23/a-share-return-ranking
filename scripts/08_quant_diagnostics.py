"""Direction 3: Quantitative Alpha Purity (Residual IC), Multi-Horizon Decay, and Turnover/Cost Analysis."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import OUTPUT_DIR
from src.data import load_prices
from src.features import build_feature_panel
from src.metrics import compute_daily_metrics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


PRES_DIR = OUTPUT_DIR / "presentation"
FIG_DIR = PRES_DIR / "figures"
RES_DIR = OUTPUT_DIR / "research"
DIAG_DIR = OUTPUT_DIR / "revised" / "diagnostics"
FIG_DIR = DIAG_DIR


def load_champion_predictions() -> Dict[str, pd.DataFrame]:
    preds_root = RES_DIR / "predictions"
    models = {
        "Ridge_CSRank": pd.read_parquet(preds_root / "s1_02_ridge_csrank_price" / "preds_test.parquet"),
        "LGBM_CSRank": pd.read_parquet(preds_root / "s1_03_lgbm_csrank_3seed" / "preds_test.parquet"),
        "DualTF_Base": pd.read_parquet(preds_root / "s3_03_temporal_csattn_transformer" / "preds_test.parquet"),
        "DualTF_Gate": pd.read_parquet(preds_root / "s4_03_transformer_csattn_gated_only" / "preds_test.parquet"),
    }
    fresh = pd.read_parquet(OUTPUT_DIR / "revised" / "test_scored.parquet")
    for name, column in [("Static_Event","static_event"),("Grand_Champion","wf_event")]:
        models[name]=fresh[["date","clean_ticker","target_log_ret",column]].rename(columns={column:"pred"})
    return models


def compute_residual_ic(
    pred_df: pd.DataFrame,
    factor_panel: pd.DataFrame,
    neutralize_cols: List[str],
) -> Dict[str, float]:
    """Cross-sectionally orthogonalize model predictions against classic factors each day,
    then measure the remaining pure Residual Rank-IC on Test period."""
    merged = pred_df.merge(
        factor_panel[["date", "clean_ticker"] + neutralize_cols],
        on=["date", "clean_ticker"],
        how="inner",
    )
    raw_ics, res_ics, r2_list = [], [], []
    for _, g in merged.groupby("date", sort=True):
        y = g["target_log_ret"].to_numpy(dtype=np.float64)
        p = g["pred"].to_numpy(dtype=np.float64)
        X = g[neutralize_cols].fillna(0.0).to_numpy(dtype=np.float64)
        # Standardize X and p cross-sectionally and include intercept
        X = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-8)
        p_z = (p - p.mean()) / (p.std() + 1e-8)
        X_design = np.column_stack([np.ones(len(p_z)), X])
        beta, _, _, _ = np.linalg.lstsq(X_design, p_z, rcond=None)
        p_hat = X_design @ beta
        resid = p_z - p_hat

        r2 = float(1.0 - np.var(resid) / (np.var(p_z) + 1e-12))
        r2_list.append(r2)
        raw_ics.append(float(spearmanr(p_z, y).statistic))
        res_ics.append(float(spearmanr(resid, y).statistic))

    res_arr = np.nan_to_num(np.array(res_ics), nan=0.0)
    raw_arr = np.nan_to_num(np.array(raw_ics), nan=0.0)
    return {
        "raw_ic": float(np.mean(raw_arr)),
        "resid_ic": float(np.mean(res_arr)),
        "resid_icir": float(np.mean(res_arr) / (np.std(res_arr, ddof=1) + 1e-12)),
        "resid_win": float(np.mean(res_arr > 0)),
        "explained_var_r2": float(np.mean(r2_list)),
    }


def compute_horizon_decay(pred_df: pd.DataFrame, prices_test: pd.DataFrame) -> Dict[str, Dict[int, float]]:
    """Compute cumulative forward Rank-IC (C_{t+H}/C_t) and marginal 1-day forward Rank-IC (C_{t+k}/C_{t+k-1})."""
    pt = prices_test.sort_values(["clean_ticker", "date"]).copy()
    g = pt.groupby("clean_ticker", sort=False)
    for h in (1, 2, 3, 5, 10):
        pt[f"cum_ret_{h}"] = np.log(g["close"].shift(-h) / pt["close"])
    for k in (1, 2, 3, 4, 5):
        pt[f"marg_ret_{k}"] = np.log(g["close"].shift(-k) / g["close"].shift(-(k - 1)))

    m = pred_df[["date", "clean_ticker", "pred"]].merge(
        pt[["date", "clean_ticker"] + [f"cum_ret_{h}" for h in (1, 2, 3, 5, 10)] + [f"marg_ret_{k}" for k in (1, 2, 3, 4, 5)]],
        on=["date", "clean_ticker"],
        how="inner",
    )

    cum_ic, marg_ic = {}, {}
    for h in (1, 2, 3, 5, 10):
        sub = m[["date", "pred", f"cum_ret_{h}"]].dropna()
        sm, _ = compute_daily_metrics(sub, pred_col="pred", target_col=f"cum_ret_{h}")
        cum_ic[h] = sm["mean_rank_ic"]
    for k in (1, 2, 3, 4, 5):
        sub = m[["date", "pred", f"marg_ret_{k}"]].dropna()
        sm, _ = compute_daily_metrics(sub, pred_col="pred", target_col=f"marg_ret_{k}")
        marg_ic[k] = sm["mean_rank_ic"]
    return {"cumulative": cum_ic, "marginal": marg_ic}


def compute_turnover_and_net_return(pred_df: pd.DataFrame, ema_alphas=(1.0, 0.5, 0.3, 0.2)) -> List[Dict[str, float]]:
    """Evaluate Top20%-Bottom20% L-S turnover and net return across signal EMA smoothing & transaction costs."""
    df = pred_df.sort_values(["clean_ticker", "date"]).copy()
    # Cross-sectionally z-score daily raw signal before temporal EMA smoothing
    g_d = df.groupby("date", sort=False)["pred"]
    df["pred_z"] = ((df["pred"] - g_d.transform("mean")) / (g_d.transform("std") + 1e-8)).fillna(0.0)

    dates = sorted(df["date"].unique())
    tickers = sorted(df["clean_ticker"].unique())
    piv_z = df.pivot(index="date", columns="clean_ticker", values="pred_z").reindex(index=dates, columns=tickers).fillna(0.0)
    piv_y = df.pivot(index="date", columns="clean_ticker", values="target_log_ret").reindex(index=dates, columns=tickers).fillna(0.0)

    available = df.pivot(index="date", columns="clean_ticker", values="istrade").loc[dates,tickers].to_numpy()==1
    Z = piv_z.to_numpy(dtype=np.float64)
    Y = piv_y.to_numpy(dtype=np.float64)
    T, N = Z.shape
    k = N // 5

    rows = []
    for alpha in ema_alphas:
        S = np.zeros_like(Z)
        S[0] = Z[0]
        for t in range(1, T):
            S[t] = alpha * Z[t] + (1.0 - alpha) * S[t - 1]

        # Daily equal-weight Long Top-20% (+1/k) / Short Bot-20% (-1/k) portfolio weights
        W = np.zeros_like(S)
        ics, gross_ls = [], []
        for t in range(T):
            pool = np.flatnonzero(available[t])
            order = pool[np.argsort(S[t,pool])]
            W[t, order[-k:]] = 1.0 / k
            W[t, order[:k]] = -1.0 / k
            ics.append(float(spearmanr(S[t,pool], Y[t,pool]).statistic))
            gross_ls.append(float(np.dot(W[t], Y[t])))

        # One-way turnover per side (sum |w_t - w_{t-1}| / 2 for gross 2.0 book -> divide by 2 for 1-side turnover)
        to = np.abs(W[1:] - W[:-1]).sum(axis=1) / 2.0  # total 1-way turnover across long+short legs (max 2.0)
        mean_to = float(np.mean(to))
        gross_arr = np.array(gross_ls)
        mean_gross_bps = float(np.mean(gross_arr) * 1e4)

        rec = {
            "ema_alpha": alpha,
            "rank_ic": float(np.mean(ics)),
            "icir": float(np.mean(ics) / (np.std(ics, ddof=1) + 1e-12)),
            "gross_ls_bps": mean_gross_bps,
            "gross_sharpe": float((np.mean(gross_arr) / (np.std(gross_arr, ddof=1) + 1e-12)) * np.sqrt(252)),
            "daily_turnover": mean_to,  # sum |Δw|/2 (1.0 = 50% of both long and short legs traded)
        }
        for cost_bps in (0, 2, 5, 10):
            # Cost deducted per day: daily_turnover * (2 * cost_bps) -> here cost_bps is one-way fee (bps)
            net_arr = gross_arr.copy()
            net_arr[0] -= 2 * cost_bps * 1e-4
            net_arr[1:] -= to * (cost_bps * 1e-4) * 2.0
            rec[f"net_bps_c{cost_bps}"] = float(np.mean(net_arr) * 1e4)
            rec[f"net_sr_c{cost_bps}"] = float((np.mean(net_arr) / (np.std(net_arr, ddof=1) + 1e-12)) * np.sqrt(252))
        rows.append(rec)
    return rows


def main() -> None:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    prices = load_prices()
    df_feat, _, _ = build_feature_panel(prices, use_news_cache=True)
    test_feat = df_feat[df_feat["split"] == "test"].copy()
    models = load_champion_predictions()

    # 1. Alpha Purity / Residual IC after stripping classic reversal + volatility + liquidity factors
    risk_factors = ["ret_1d", "ret_sum_5d", "hl_range", "close_to_vwap", "log_amount", "ret_std_15d"]
    print("=== 1. Alpha Purity: Residual Rank-IC After Neutralizing 6 Classic A-Share Factors ===", flush=True)
    purity = {}
    for name, pdf in models.items():
        res = compute_residual_ic(pdf, test_feat, risk_factors)
        purity[name] = res
        print(
            f"  {name:18s} | Raw IC={res['raw_ic']:+.4f} -> Pure Residual IC={res['resid_ic']:+.4f} "
            f"(ICIR={res['resid_icir']:+.3f}, Win={res['resid_win']*100:.1f}%, Linear-R²={res['explained_var_r2']*100:.1f}%)",
            flush=True,
        )

    # 2. Multi-Horizon Alpha Decay
    print("\n=== 2. Multi-Horizon Alpha Decay (Cumulative H=1..10d & Marginal Day k=1..5) ===", flush=True)
    decay = {}
    for name in ("Ridge_CSRank", "LGBM_CSRank", "DualTF_Gate", "Grand_Champion"):
        decay[name] = compute_horizon_decay(models[name], test_feat)
        c = decay[name]["cumulative"]
        mg = decay[name]["marginal"]
        print(
            f"  {name:18s} | Cum H=(1:{c[1]:+.4f}, 2:{c[2]:+.4f}, 3:{c[3]:+.4f}, 5:{c[5]:+.4f}, 10:{c[10]:+.4f}) "
            f"| Marg d=(1:{mg[1]:+.4f}, 2:{mg[2]:+.4f}, 3:{mg[3]:+.4f}, 4:{mg[4]:+.4f}, 5:{mg[5]:+.4f})",
            flush=True,
        )

    # 3. Turnover & EMA Smoothing / Cost Analysis on Final Grand Champion
    print("\n=== 3. Signal EMA Smoothing, Turnover & Net L-S Sensitivity (Grand_Champion) ===", flush=True)
    # Rank on complete predictions and use only day-t tradability to choose holdings.
    full = pd.read_parquet(OUTPUT_DIR / "revised" / "predictions_full.parquet")
    signal = full[["date","clean_ticker","wf_event"]].rename(columns={"wf_event":"pred"})
    trades = signal.merge(test_feat[["date","clean_ticker","istrade","target_log_ret"]],
                          on=["date","clean_ticker"],validate="1:1")
    trades = trades[trades.date < trades.date.max()]
    to_rows = compute_turnover_and_net_return(trades)
    for r in to_rows:
        print(
            f"  EMA alpha={r['ema_alpha']:.1f} | IC={r['rank_ic']:+.4f} (ICIR={r['icir']:+.3f}) | "
            f"Turnover={r['daily_turnover']*100:5.1f}% | Gross={r['gross_ls_bps']:+.1f}bps (SR={r['gross_sharpe']:+.2f}) | "
            f"Net@2bps={r['net_bps_c2']:+.1f} | Net@5bps={r['net_bps_c5']:+.1f}",
            flush=True,
        )

    out_payload = {"alpha_purity": purity, "horizon_decay": decay, "turnover_ema": to_rows}
    (DIAG_DIR / "quant_diagnostics.json").write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Generate 3-panel publication figure (Fig 7)
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9))

    # Panel A: Raw IC vs Pure Residual IC (after neutralizing 6 classic factors!)
    ax = axes[0]
    m_names = ["LGBM_CSRank", "Ridge_CSRank", "DualTF_Base", "DualTF_Gate", "Grand_Champion"]
    m_short = ["LGBM\nCSRank", "Ridge\nCSRank", "DualTF\nBase", "DualTF\n+Gate", "Grand\nChampion"]
    raw_v = [purity[k]["raw_ic"] for k in m_names]
    res_v = [purity[k]["resid_ic"] for k in m_names]
    x = np.arange(len(m_names))
    w = 0.36
    ax.bar(x - w / 2, raw_v, width=w, color="#4c78a8", alpha=0.88, label="Raw Test Rank-IC")
    ax.bar(x + w / 2, res_v, width=w, color="#2f855a", alpha=0.92, label="Pure Residual IC (6-Factor Neutral)")
    for xi, rv, pv in zip(x, raw_v, res_v):
        ax.text(xi - w / 2, rv + 0.0015, f"{rv:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(xi + w / 2, pv + 0.0015, f"{pv:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#22543d")
    ax.set_xticks(x)
    ax.set_xticklabels(m_short, fontsize=8.3)
    ax.set_ylabel("Test period Daily Mean Rank-IC")
    ax.set_ylim(0, 0.088)
    ax.set_title("A. Alpha Purity: Six-factor residual IC")
    ax.grid(axis="y", alpha=0.35)
    ax.legend(fontsize=7.8, loc="upper left")

    # Panel B: Marginal Day-by-Day Alpha Decay (k=1..5) & Cumulative H=1..10
    ax = axes[1]
    ks = [1, 2, 3, 4, 5]
    for name, col, mk in [
        ("Grand_Champion", "#553c9a", "o"),
        ("DualTF_Gate", "#2f855a", "s"),
        ("Ridge_CSRank", "#3182ce", "^"),
        ("LGBM_CSRank", "#dd6b20", "d"),
    ]:
        ys = [decay[name]["marginal"][k] for k in ks]
        ax.plot(ks, ys, marker=mk, linewidth=2.0, color=col, label=name)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(ks)
    ax.set_xticklabels([f"Day t+{k}" for k in ks], fontsize=8.5)
    ax.set_ylabel("Marginal Single-Day Forward Rank-IC")
    ax.set_title("B. Alpha Decay Curve Across Forward Horizons")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel C: Turnover Reduction via Signal EMA Smoothing (IC vs Daily Turnover)
    ax = axes[2]
    alphas = [r["ema_alpha"] for r in to_rows]
    tos = [r["daily_turnover"] * 100.0 for r in to_rows]
    ics = [r["rank_ic"] for r in to_rows]
    gross_s = [r["gross_ls_bps"] for r in to_rows]

    ax_r = ax.twinx()
    l1 = ax.plot(alphas, tos, marker="o", linewidth=2.2, color="#c53030", label="Daily Portfolio Turnover % (left)")
    l2 = ax_r.plot(alphas, ics, marker="s", linewidth=2.2, color="#2f855a", label="Test Rank-IC (right)")
    for a, to_v, ic_v in zip(alphas, tos, ics):
        ax.text(a, to_v + 4.0, f"{to_v:.0f}%", ha="center", fontsize=8, color="#c53030")
        ax_r.text(a, ic_v - 0.0035, f"{ic_v:.3f}", ha="center", fontsize=8, color="#22543d", fontweight="bold")
    ax.invert_xaxis()
    ax.set_xlabel("EMA Smoothing α (1.0 = Raw Daily Signal, 0.2 = Smooth)")
    ax.set_ylabel("One-Way Book Turnover (%)", color="#c53030")
    ax_r.set_ylabel("Test period Rank-IC", color="#22543d")
    ax.set_ylim(20, 145)
    ax_r.set_ylim(0.035, 0.082)
    ax.set_title("C. Turnover vs Alpha Trade-Off (EMA Smoothing)")
    ax.grid(True, alpha=0.35)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=7.8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig7_alpha_purity_decay_turnover.png", dpi=180)
    plt.close(fig)
    print(f"\nSaved Fig 7 & quant diagnostics to {DIAG_DIR}", flush=True)


if __name__ == "__main__":
    main()
