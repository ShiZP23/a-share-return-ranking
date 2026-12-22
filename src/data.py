"""Leak-free data loading, strict 15:00 CST news alignment, and daily news aggregation."""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

import json
from .news_clean import deduplicate_news
from .config import CACHE_DIR, HORIZON_DAYS, SPLITS_DIR, SPLIT_NAMES, TIMEZONE


def load_prices(splits: Iterable[str] = SPLIT_NAMES) -> pd.DataFrame:
    """Load prices across splits with zero-padded ticker IDs and strict within-split labels."""
    dfs = []
    for split in splits:
        path = SPLITS_DIR / split / "prices.csv"
        df = pd.read_csv(path, dtype={"clean_ticker": str})
        df["clean_ticker"] = df["clean_ticker"].str.strip().str.zfill(6)
        df["date"] = pd.to_datetime(df["date"]).dt.as_unit("ns").dt.tz_localize(TIMEZONE)
        df["split"] = split
        dfs.append(df)

    prices = pd.concat(dfs, ignore_index=True)
    prices = prices.sort_values(["clean_ticker", "date"]).reset_index(drop=True)

    # Target label is computed strictly WITHIN each split so train never peeks into val,
    # and val never peeks into test.
    grp_split = prices.groupby(["split", "clean_ticker"], sort=False)
    next_close = grp_split["close"].shift(-HORIZON_DAYS)
    next_istrade = grp_split["istrade"].shift(-HORIZON_DAYS)

    prices["target_log_ret"] = np.log(next_close / prices["close"])
    prices["next_istrade"] = next_istrade
    prices["is_valid_target"] = (
        (prices["istrade"] == 1.0)
        & (prices["next_istrade"] == 1.0)
        & prices["target_log_ret"].notna()
        & np.isfinite(prices["target_log_ret"])
    )
    return prices


def load_news(
    splits: Iterable[str] = SPLIT_NAMES,
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Load news parquet files across splits with normalized ticker and Asia/Shanghai timestamps."""
    dfs = []
    for split in splits:
        path = SPLITS_DIR / split / "news.parquet"
        df = pd.read_parquet(path, columns=list(columns) if columns is not None else None)
        if "clean_ticker" in df.columns:
            df["clean_ticker"] = df["clean_ticker"].astype(str).str.strip().str.zfill(6)
        if "newsts" in df.columns:
            ts = pd.to_datetime(df["newsts"], utc=True).dt.as_unit("ns").dt.tz_convert(TIMEZONE)
            df["newsts"] = ts
        df["split"] = split
        dfs.append(df)

    news = pd.concat(dfs, ignore_index=True)
    return news


def align_news_to_trading_day(
    news_df: pd.DataFrame,
    trading_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Causally map each news timestamp into its market-close bucket (T_{k-1}, T_k] -> T_k.

    Any news published strictly after T_k (15:00:00 CST on day k) is assigned to day k+1,
    guaranteeing zero lookahead bias when predicting T_k -> T_{k+1}.
    """
    sorted_dates = pd.DatetimeIndex(sorted(pd.unique(trading_dates))).as_unit("ns")
    if sorted_dates.tz is None:
        sorted_dates = sorted_dates.tz_localize(TIMEZONE)
    else:
        sorted_dates = sorted_dates.tz_convert(TIMEZONE)

    close_ns = sorted_dates.tz_convert("UTC").asi8
    news_ns = news_df["newsts"].dt.as_unit("ns").dt.tz_convert("UTC").astype("int64").to_numpy()

    idx = np.searchsorted(close_ns, news_ns, side="left")
    keep = idx < len(sorted_dates)

    aligned = news_df.loc[keep].copy()
    aligned["aligned_date"] = sorted_dates[idx[keep]]

    # Hard causal invariant check: every aligned news item must occur at or before close
    if not (aligned["newsts"] <= aligned["aligned_date"]).all():
        raise AssertionError("Causal alignment violated: found news after aligned market close!")

    return aligned


def build_daily_news_table(
    prices: pd.DataFrame,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Aggregate causal daily news features per (clean_ticker, date).

    Returns a DataFrame indexed by (clean_ticker, date) aligned to trading days.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "daily_news_agg_v2.parquet"
    if use_cache and cache_path.exists():
        cached = pd.read_parquet(cache_path)
        cached["clean_ticker"] = cached["clean_ticker"].astype(str).str.zfill(6)
        cached["date"] = pd.to_datetime(cached["date"], utc=True).dt.as_unit("ns").dt.tz_convert(TIMEZONE)
        return cached

    cols = [
        "clean_ticker",
        "newsid",
        "newstitle",
        "newsts",
        "relevance",
        "emotionindicator",
        "emotionweight",
    ]
    news = load_news(columns=cols)
    trading_dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
    aligned = align_news_to_trading_day(news, trading_dates)

    n_aligned = len(aligned)
    aligned = deduplicate_news(aligned)
    audit = dict(raw=len(news), aligned=n_aligned, retained=len(aligned), removed=n_aligned-len(aligned))
    cache_path.with_suffix(".json").write_text(json.dumps(audit, indent=2))
    print("News audit", audit, flush=True)
    # Map emotionindicator: 0 -> 0 (neutral), 1 -> +1 (positive), 2 -> -1 (negative)
    emo = aligned["emotionindicator"].to_numpy()
    polarity = np.where(emo == 1, 1.0, np.where(emo == 2, -1.0, 0.0))
    rel = aligned["relevance"].fillna(0.0).to_numpy(dtype=np.float64)
    w = aligned["emotionweight"].fillna(0.0).to_numpy(dtype=np.float64)

    aligned["polarity"] = polarity
    aligned["is_pos"] = (emo == 1).astype(np.float32)
    aligned["is_neg"] = (emo == 2).astype(np.float32)
    aligned["is_neu"] = (emo == 0).astype(np.float32)
    aligned["rel_x_w"] = rel * w
    aligned["weighted_sent"] = polarity * rel * w
    aligned["rel_sent"] = polarity * rel

    # Intraday (09:30 - 15:00 on the same calendar day as aligned_date) vs overnight/off-hours
    same_day = aligned["newsts"].dt.date == aligned["aligned_date"].dt.date
    hhmm = aligned["newsts"].dt.hour * 100 + aligned["newsts"].dt.minute
    is_intraday = (same_day & (hhmm >= 930) & (hhmm <= 1500)).astype(np.float32)
    aligned["is_intraday"] = is_intraday
    aligned["intraday_wsent"] = aligned["weighted_sent"] * is_intraday
    aligned["overnight_wsent"] = aligned["weighted_sent"] * (1.0 - is_intraday)

    agg = (
        aligned.groupby(["clean_ticker", "aligned_date"], sort=False)
        .agg(
            news_cnt=("newsid", "count"),
            news_rel_sum=("relevance", "sum"),
            news_rel_mean=("relevance", "mean"),
            news_rel_max=("relevance", "max"),
            news_pos_cnt=("is_pos", "sum"),
            news_neg_cnt=("is_neg", "sum"),
            news_neu_cnt=("is_neu", "sum"),
            news_pol_sum=("polarity", "sum"),
            news_pol_mean=("polarity", "mean"),
            news_pol_std=("polarity", "std"),
            news_rw_sum=("rel_x_w", "sum"),
            news_wsent_sum=("weighted_sent", "sum"),
            news_rsent_sum=("rel_sent", "sum"),
            news_intraday_cnt=("is_intraday", "sum"),
            news_intraday_wsent=("intraday_wsent", "sum"),
            news_overnight_wsent=("overnight_wsent", "sum"),
        )
        .reset_index()
        .rename(columns={"aligned_date": "date"})
    )

    agg["news_wsent_mean"] = agg["news_wsent_sum"] / (agg["news_rw_sum"] + 1e-6)
    agg["news_rsent_mean"] = agg["news_rsent_sum"] / (agg["news_rel_sum"] + 1e-6)
    agg["news_pol_std"] = agg["news_pol_std"].fillna(0.0)
    agg["news_pos_ratio"] = agg["news_pos_cnt"] / (agg["news_cnt"] + 1e-6)
    agg["news_neg_ratio"] = agg["news_neg_cnt"] / (agg["news_cnt"] + 1e-6)
    agg["news_intraday_ratio"] = agg["news_intraday_cnt"] / (agg["news_cnt"] + 1e-6)

    agg.to_parquet(cache_path, index=False)
    return agg
