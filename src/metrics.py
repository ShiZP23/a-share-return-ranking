"""Unified evaluation metrics: MSE, Daily Rank-IC, ICIR, Win Rate, and Quintile Spread."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def compute_daily_metrics(
    df_eval: pd.DataFrame,
    pred_col: str = "pred",
    target_col: str = "target",
    date_col: str = "date",
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Compute overall and per-day evaluation metrics on valid rows.

    Parameters
    ----------
    df_eval : pd.DataFrame
        Must contain `date_col`, `pred_col`, `target_col` on valid (tradable, non-NaN) rows.

    Returns
    -------
    summary : dict
        Aggregated metrics: mse, rmse, mean_rank_ic, std_rank_ic, rank_icir,
        rank_ic_win_rate, mean_pearson_ic, ls_daily_mean, ls_sharpe_ann, n_days, n_samples.
    daily_df : pd.DataFrame
        Per-day series of rank_ic, pearson_ic, mse, top20_ret, bot20_ret, ls_ret, n_stocks.
    """
    valid = df_eval[[date_col, pred_col, target_col]].dropna().copy()
    if len(valid) == 0:
        raise ValueError("No valid rows available for evaluation.")

    overall_mse = float(np.mean((valid[pred_col].to_numpy() - valid[target_col].to_numpy()) ** 2))

    records = []
    for dt, g in valid.groupby(date_col, sort=True):
        y_true = g[target_col].to_numpy(dtype=np.float64)
        y_pred = g[pred_col].to_numpy(dtype=np.float64)
        n = len(y_true)
        if n < 5:
            continue

        day_mse = float(np.mean((y_pred - y_true) ** 2))

        if np.std(y_pred) < 1e-12 or np.std(y_true) < 1e-12:
            ric = 0.0
            pic = 0.0
        else:
            ric_val = spearmanr(y_pred, y_true).statistic
            pic_val = pearsonr(y_pred, y_true).statistic
            ric = 0.0 if np.isnan(ric_val) else float(ric_val)
            pic = 0.0 if np.isnan(pic_val) else float(pic_val)

        # Top 20% vs Bottom 20% equal-weight spread (diagnostic economic metric)
        k = max(1, n // 5)
        order = np.argsort(y_pred)
        bot_ret = float(np.mean(y_true[order[:k]]))
        top_ret = float(np.mean(y_true[order[-k:]]))
        ls_ret = top_ret - bot_ret

        records.append(
            {
                "date": dt,
                "n_stocks": n,
                "mse": day_mse,
                "rank_ic": ric,
                "pearson_ic": pic,
                "top20_ret": top_ret,
                "bot20_ret": bot_ret,
                "ls_ret": ls_ret,
            }
        )

    daily_df = pd.DataFrame(records)
    ric_arr = daily_df["rank_ic"].to_numpy(dtype=np.float64)
    pic_arr = daily_df["pearson_ic"].to_numpy(dtype=np.float64)
    ls_arr = daily_df["ls_ret"].to_numpy(dtype=np.float64)

    mean_ric = float(np.mean(ric_arr))
    std_ric = float(np.std(ric_arr, ddof=1)) if len(ric_arr) > 1 else 0.0
    icir = float(mean_ric / std_ric) if std_ric > 1e-12 else 0.0

    mean_ls = float(np.mean(ls_arr))
    std_ls = float(np.std(ls_arr, ddof=1)) if len(ls_arr) > 1 else 0.0
    ls_sharpe = float((mean_ls / std_ls) * np.sqrt(252)) if std_ls > 1e-12 else 0.0

    summary = {
        "n_days": int(len(daily_df)),
        "n_samples": int(len(valid)),
        "mse": overall_mse,
        "rmse": float(np.sqrt(overall_mse)),
        "mean_rank_ic": mean_ric,
        "std_rank_ic": std_ric,
        "rank_icir": icir,
        "rank_icir_ann": float(icir * np.sqrt(252)),
        "rank_ic_win_rate": float(np.mean(ric_arr > 0.0)),
        "mean_pearson_ic": float(np.mean(pic_arr)),
        "ls_daily_bps": float(mean_ls * 1e4),
        "ls_sharpe_ann": ls_sharpe,
    }
    return summary, daily_df


def format_metrics_line(name: str, split: str, m: Dict[str, float]) -> str:
    return (
        f"[{name:24s} | {split:5s}] "
        f"MSE={m['mse']:.6e} | Rank-IC={m['mean_rank_ic']:+.4f} "
        f"(ICIR={m['rank_icir']:+.3f}, Win={m['rank_ic_win_rate']*100:4.1f}%) | "
        f"L-S={m['ls_daily_bps']:+5.1f}bps/d (SR={m['ls_sharpe_ann']:+.2f}) | days={m['n_days']}"
    )
