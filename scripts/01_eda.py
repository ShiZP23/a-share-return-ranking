"""Step 1: Comprehensive EDA on prices & news, causal checks, and single-factor IC diagnostics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import EDA_DIR, SPLIT_NAMES
from src.data import align_news_to_trading_day, build_daily_news_table, load_news, load_prices
from src.metrics import compute_daily_metrics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. Loading Prices ===")
    prices = load_prices()
    print(f"Total price rows: {len(prices):,}, tickers: {prices['clean_ticker'].nunique()}, dates: {prices['date'].nunique()}")

    # Verify close_return vs close / prev_close - 1
    prev_close = prices.groupby("clean_ticker")["close"].shift(1)
    calc_ret = prices["close"] / prev_close - 1.0
    diff = (calc_ret - prices["close_return"]).dropna().abs()
    print(f"Max |close_return - (close/prev_close - 1)|: {diff.max():.3e}, median: {diff.median():.3e}")

    # Verify close vs close_nr * adj
    adj_diff = (prices["close"] - prices["close_nr"] * prices["adj"]).abs()
    print(f"Max |close - close_nr * adj|: {adj_diff.max():.3e}")

    # Check split-level stats & target distribution
    split_stats = {}
    for split in SPLIT_NAMES:
        sub = prices[prices["split"] == split]
        valid = sub[sub["is_valid_target"]]
        y = valid["target_log_ret"].to_numpy()
        split_stats[split] = {
            "n_dates": int(sub["date"].nunique()),
            "n_valid_target_dates": int(valid["date"].nunique()),
            "date_min": str(sub["date"].min()),
            "date_max": str(sub["date"].max()),
            "n_rows": int(len(sub)),
            "n_valid_targets": int(len(valid)),
            "istrade_zero_rows": int((sub["istrade"] != 1.0).sum()),
            "target_mean": float(np.mean(y)),
            "target_std": float(np.std(y)),
            "target_var_zero_mse": float(np.mean(y ** 2)),
            "target_q01": float(np.quantile(y, 0.01)),
            "target_q50": float(np.quantile(y, 0.50)),
            "target_q99": float(np.quantile(y, 0.99)),
        }
        print(
            f"  [{split:5s}] dates={split_stats[split]['n_dates']} "
            f"(valid_y_dates={split_stats[split]['n_valid_target_dates']}), "
            f"zero-pred MSE={split_stats[split]['target_var_zero_mse']:.6e}, "
            f"std={split_stats[split]['target_std']:.4f}, "
            f"q01/q99=({split_stats[split]['target_q01']:+.4f}, {split_stats[split]['target_q99']:+.4f})"
        )

    print("\n=== 2. Loading & Auditing News ===")
    news_meta = load_news(
        columns=["clean_ticker", "newsid", "newsts", "relevance", "emotionindicator", "emotionweight"]
    )
    print(f"Total news rows: {len(news_meta):,}, unique newsid: {news_meta['newsid'].nunique():,}")
    print(f"News unique tickers: {news_meta['clean_ticker'].nunique()}")
    price_tickers = set(prices["clean_ticker"].unique())
    news_tickers = set(news_meta["clean_ticker"].unique())
    print(f"Ticker overlap: {len(price_tickers & news_tickers)} / {len(price_tickers)} price tickers")
    print("Emotion indicator distribution:")
    print(news_meta["emotionindicator"].value_counts(dropna=False).sort_index().to_dict())
    print("News nulls:", news_meta.isnull().sum().to_dict())

    for split in SPLIT_NAMES:
        ns = news_meta[news_meta["split"] == split]
        print(f"  [news {split:5s}] count={len(ns):,}, min={ns['newsts'].min()}, max={ns['newsts'].max()}")

    # Check intraday publishing hour distribution (Asia/Shanghai)
    hours = news_meta["newsts"].dt.hour
    after_close_ratio = float((hours >= 15).mean())
    print(f"Share of news published at/after 15:00 CST: {after_close_ratio*100:.1f}% (CRITICAL for causal alignment!)")

    # Align and aggregate daily news (also warms cache)
    daily_news = build_daily_news_table(prices, use_cache=False)
    merged = prices.merge(daily_news, on=["clean_ticker", "date"], how="left")
    merged["news_cnt"] = merged["news_cnt"].fillna(0.0)
    merged["news_wsent_mean"] = merged["news_wsent_mean"].fillna(0.0)
    merged["news_wsent_sum"] = merged["news_wsent_sum"].fillna(0.0)

    coverage = float((merged["news_cnt"] > 0).mean())
    print(f"Stock-day news coverage (at least 1 news item in (T_{{t-1}}, T_t]): {coverage*100:.1f}%")
    print(f"Mean news per stock-day: {merged['news_cnt'].mean():.2f}, median: {merged['news_cnt'].median():.1f}, p95: {merged['news_cnt'].quantile(0.95):.1f}")

    print("\n=== 3. Quick Single-Factor Rank-IC Scan (Train vs Val) ===")
    # Simple raw features (strictly causal) to understand A-share signal structure
    g = merged.groupby("clean_ticker", sort=False)
    merged["f_ret_1d"] = np.log(merged["close"] / g["close"].shift(1))
    merged["f_ret_5d"] = np.log(merged["close"] / g["close"].shift(5))
    merged["f_ret_15d"] = np.log(merged["close"] / g["close"].shift(15))
    merged["f_intraday_ret"] = np.log(merged["close"] / merged["open"])
    merged["f_overnight_ret"] = np.log(merged["open"] / g["close"].shift(1))
    merged["f_hl_range"] = (merged["high"] - merged["low"]) / (merged["close"] + 1e-8)
    merged["f_close_vwap"] = np.log(merged["close"] / (merged["vwap"] + 1e-8))
    merged["f_log_vol"] = np.log1p(merged["vol"].clip(lower=0))
    merged["f_vol_ratio_5"] = merged["vol"] / (g["vol"].transform(lambda s: s.rolling(5, min_periods=1).mean()) + 1e-8)
    merged["f_news_cnt_log"] = np.log1p(merged["news_cnt"])
    merged["f_news_wsent_mean"] = merged["news_wsent_mean"]
    merged["f_news_wsent_sum"] = merged["news_wsent_sum"]
    merged["f_news_wsent_5d"] = g["news_wsent_sum"].transform(lambda s: s.rolling(5, min_periods=1).mean())

    factor_cols = [c for c in merged.columns if c.startswith("f_")]
    factor_table = {}
    for fc in factor_cols:
        row = {}
        for split in ("train", "val"):
            sub = merged[(merged["split"] == split) & merged["is_valid_target"]]
            m, _ = compute_daily_metrics(sub, pred_col=fc, target_col="target_log_ret")
            row[f"{split}_rank_ic"] = m["mean_rank_ic"]
            row[f"{split}_icir"] = m["rank_icir"]
        factor_table[fc] = row
        print(
            f"  {fc:20s} | Train Rank-IC={row['train_rank_ic']:+.4f} (ICIR={row['train_icir']:+.3f}) "
            f"| Val Rank-IC={row['val_rank_ic']:+.4f} (ICIR={row['val_icir']:+.3f})"
        )

    # Save JSON summary
    eda_summary = {
        "split_stats": split_stats,
        "news_total_rows": int(len(news_meta)),
        "news_after_1500_ratio": after_close_ratio,
        "stock_day_news_coverage": coverage,
        "single_factor_ic": factor_table,
    }
    with open(EDA_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2, ensure_ascii=False)

    # Generate concise diagnostic figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # (a) Target log return distribution by split
    ax = axes[0, 0]
    for split, color in zip(SPLIT_NAMES, ["#1f77b4", "#ff7f0e", "#2ca02c"]):
        y = prices.loc[(prices["split"] == split) & prices["is_valid_target"], "target_log_ret"].clip(-0.12, 0.12)
        ax.hist(y, bins=80, density=True, alpha=0.45, label=split, color=color)
    ax.set_title("Next-Day Log Return Distribution (clipped ±12%)")
    ax.set_xlabel("Log Return")
    ax.legend()

    # (b) News publication hour distribution (CST)
    ax = axes[0, 1]
    hour_counts = hours.value_counts().sort_index()
    colors = ["#4c78a8" if h < 15 else "#e45756" for h in hour_counts.index]
    ax.bar(hour_counts.index, hour_counts.values / 1e3, color=colors)
    ax.axvline(14.5, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("News Publishing Hour (Asia/Shanghai)\nRed = After 15:00 Close (assigned to T+1)")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("News Count (thousands)")

    # (c) Daily total news count over time
    ax = axes[1, 0]
    daily_tot = merged.groupby("date")["news_cnt"].sum()
    ax.plot(daily_tot.index, daily_tot.values, linewidth=0.9, color="#4c78a8")
    ax.set_title("Daily Aligned News Volume Across 308 Stocks")
    ax.set_ylabel("Daily News Items")

    # (d) Single-factor Train vs Val Rank-IC bar chart
    ax = axes[1, 1]
    names = list(factor_table.keys())
    tr_ics = [factor_table[k]["train_rank_ic"] for k in names]
    va_ics = [factor_table[k]["val_rank_ic"] for k in names]
    x = np.arange(len(names))
    w = 0.38
    ax.barh(x - w / 2, tr_ics, height=w, label="Train", color="#4c78a8")
    ax.barh(x + w / 2, va_ics, height=w, label="Val", color="#f58518")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(x)
    ax.set_yticklabels([n.replace("f_", "") for n in names], fontsize=8)
    ax.set_title("Single-Factor Daily Mean Rank-IC (Train vs Val)")
    ax.legend()

    plt.tight_layout()
    fig.savefig(EDA_DIR / "eda_overview.png", dpi=160)
    plt.close(fig)
    print(f"\nSaved EDA artifacts to {EDA_DIR}")


if __name__ == "__main__":
    main()
