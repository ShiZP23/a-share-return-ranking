"""Feature engineering strictly within the 15-day causal lookback window."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from .config import CACHE_DIR
from .data import build_daily_news_table


NLP_DAILY_COLS: List[str] = [
    "news_text_alpha_reg",
    "news_text_alpha_abs",
    "news_event_alpha_deid",
    "news_unique_cnt_log",
    "news_highrel_cnt_log",
    "news_highrel_sent",
    "ev_earnings_pos",
    "ev_earnings_neg",
    "ev_buyback_div",
    "ev_reduce_pledge",
    "ev_risk_reg",
    "ev_order_deal",
    "ev_adr_hk",
]

BGE_DAILY_COLS: List[str] = [
    "bge_alpha_raw",
    "bge_alpha_innov",
    "bge_alpha_innov_abs",
    "bge_novelty",
    "bge_pca_0",
    "bge_pca_1",
    "bge_pca_2",
    "bge_pca_3",
]


PRICE_DAILY_COLS: List[str] = [
    "ret_1d",
    "vwap_ret_1d",
    "intraday_ret",
    "overnight_ret",
    "hl_range",
    "upper_shadow",
    "lower_shadow",
    "close_pos",
    "close_to_vwap",
    "log_vol",
    "log_amount",
]

FIN_PRIOR_DAILY_COLS: List[str] = [
    "amihud_illiq",
    "parkinson_vol",
    "ret_abs",
    "limit_up_flag",
    "limit_down_flag",
]

NEWS_DAILY_COLS: List[str] = [
    "has_news",
    "log_news_cnt",
    "news_rel_sum_log",
    "news_rel_max",
    "news_wsent_mean",
    "news_wsent_sum",
    "news_pol_std",
    "news_pos_ratio",
    "news_neg_ratio",
    "news_intraday_wsent",
    "news_overnight_wsent",
]


def _cs_zscore(df: pd.DataFrame, cols: List[str], clip: float = 5.0) -> pd.DataFrame:
    """Cross-sectional z-score per trading day (zero temporal leakage)."""
    grp = df.groupby("date", sort=False)
    out = {}
    for c in cols:
        mean = grp[c].transform("mean")
        std = grp[c].transform("std").replace(0.0, np.nan)
        z = ((df[c] - mean) / (std + 1e-8)).fillna(0.0).clip(-clip, clip)
        out[f"{c}_csz"] = z.astype(np.float32)
    return pd.DataFrame(out, index=df.index)


def build_feature_panel(
    prices: pd.DataFrame,
    use_news_cache: bool = True,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Build merged daily panel with strictly causal <=15-day price & news features.

    Returns
    -------
    df : pd.DataFrame
        Sorted by (clean_ticker, date) with engineered features and target columns.
    price_features : list[str]
        Column names of price-only tabular features.
    news_features : list[str]
        Column names of news-related tabular features.
    """
    daily_news = build_daily_news_table(prices, use_cache=use_news_cache)
    df = prices.merge(daily_news, on=["clean_ticker", "date"], how="left")
    df = df.sort_values(["clean_ticker", "date"]).reset_index(drop=True)

    # --- 1. Base daily price-volume features (day t only, scale-invariant) ---
    eps = 1e-8
    close = df["close"].to_numpy(dtype=np.float64)
    open_ = df["open"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    vwap = df["vwap"].to_numpy(dtype=np.float64)
    vol = np.clip(df["vol"].to_numpy(dtype=np.float64), 0.0, None)
    close_nr = np.clip(df["close_nr"].to_numpy(dtype=np.float64), 0.0, None)

    ret_1d = np.log1p(np.clip(df["close_return"].to_numpy(dtype=np.float64), -0.95, 5.0))
    vwap_ret_1d = np.log1p(np.clip(df["vwap_return"].to_numpy(dtype=np.float64), -0.95, 5.0))
    intraday_ret = np.log(np.clip(close / (open_ + eps), 1e-4, 1e4))
    overnight_ret = ret_1d - intraday_ret

    df["ret_1d"] = ret_1d.astype(np.float32)
    df["vwap_ret_1d"] = vwap_ret_1d.astype(np.float32)
    df["intraday_ret"] = intraday_ret.astype(np.float32)
    df["overnight_ret"] = overnight_ret.astype(np.float32)
    df["hl_range"] = ((high - low) / (close + eps)).astype(np.float32)
    df["upper_shadow"] = ((high - np.maximum(open_, close)) / (close + eps)).astype(np.float32)
    df["lower_shadow"] = ((np.minimum(open_, close) - low) / (close + eps)).astype(np.float32)
    df["close_pos"] = ((close - low) / (high - low + eps)).astype(np.float32)
    df["close_to_vwap"] = np.log(np.clip(close / (vwap + eps), 1e-4, 1e4)).astype(np.float32)
    df["log_vol"] = np.log1p(vol).astype(np.float32)
    df["log_amount"] = np.log1p(vol * close_nr).astype(np.float32)

    # A-share financial microstructure priors (strictly day t, zero leakage)
    amount = vol * close_nr
    df["amihud_illiq"] = np.log1p(np.abs(ret_1d) / (amount / 1e4 + 1e-4)).astype(np.float32)
    log_hl = np.log(np.clip(high / (low + eps), 1.0, 10.0))
    df["parkinson_vol"] = (log_hl ** 2 / (4.0 * np.log(2.0))).astype(np.float32)
    df["ret_abs"] = np.abs(ret_1d).astype(np.float32)
    raw_close_ret = df["close_return"].to_numpy(dtype=np.float64)
    df["limit_up_flag"] = (raw_close_ret >= 0.095).astype(np.float32)
    df["limit_down_flag"] = (raw_close_ret <= -0.095).astype(np.float32)

    # --- 2. Base daily news features (causally aligned to (T_{t-1}, T_t]) ---
    raw_news_fill_zero = [
        "news_cnt",
        "news_rel_sum",
        "news_rel_max",
        "news_wsent_mean",
        "news_wsent_sum",
        "news_pol_std",
        "news_pos_ratio",
        "news_neg_ratio",
        "news_intraday_wsent",
        "news_overnight_wsent",
    ]
    for c in raw_news_fill_zero:
        df[c] = df[c].fillna(0.0).astype(np.float32)

    df["has_news"] = (df["news_cnt"] > 0).astype(np.float32)
    df["log_news_cnt"] = np.log1p(df["news_cnt"]).astype(np.float32)
    df["news_rel_sum_log"] = np.log1p(df["news_rel_sum"]).astype(np.float32)

    # --- 3. Multi-scale rolling features strictly within 15-day window [t-14, t] ---
    g = df.groupby("clean_ticker", sort=False)
    price_feats: List[str] = list(PRICE_DAILY_COLS)
    news_feats: List[str] = list(NEWS_DAILY_COLS)
    new_cols = {}

    # Multi-horizon cumulative returns & volatility (window <= 15)
    for w in (3, 5, 10, 15):
        new_cols[f"ret_sum_{w}d"] = g["ret_1d"].transform(lambda s: s.rolling(w, min_periods=1).sum()).astype(np.float32)
        new_cols[f"ret_std_{w}d"] = g["ret_1d"].transform(lambda s: s.rolling(w, min_periods=2).std()).fillna(0.0).astype(np.float32)
        new_cols[f"vwap_ret_sum_{w}d"] = g["vwap_ret_1d"].transform(lambda s: s.rolling(w, min_periods=1).sum()).astype(np.float32)
        new_cols[f"intraday_sum_{w}d"] = g["intraday_ret"].transform(lambda s: s.rolling(w, min_periods=1).sum()).astype(np.float32)
        new_cols[f"overnight_sum_{w}d"] = g["overnight_ret"].transform(lambda s: s.rolling(w, min_periods=1).sum()).astype(np.float32)
        new_cols[f"hl_mean_{w}d"] = g["hl_range"].transform(lambda s: s.rolling(w, min_periods=1).mean()).astype(np.float32)
        new_cols[f"close_to_vwap_mean_{w}d"] = g["close_to_vwap"].transform(lambda s: s.rolling(w, min_periods=1).mean()).astype(np.float32)
        new_cols[f"close_pos_mean_{w}d"] = g["close_pos"].transform(lambda s: s.rolling(w, min_periods=1).mean()).astype(np.float32)

        vol_ma = g["vol"].transform(lambda s: s.rolling(w, min_periods=1).mean())
        new_cols[f"vol_ratio_{w}d"] = np.log1p(df["vol"] / (vol_ma + 1e-6)).astype(np.float32)
        new_cols[f"vol_std_{w}d"] = g["log_vol"].transform(lambda s: s.rolling(w, min_periods=2).std()).fillna(0.0).astype(np.float32)

        price_feats.extend(
            [
                f"ret_sum_{w}d",
                f"ret_std_{w}d",
                f"vwap_ret_sum_{w}d",
                f"intraday_sum_{w}d",
                f"overnight_sum_{w}d",
                f"hl_mean_{w}d",
                f"close_to_vwap_mean_{w}d",
                f"close_pos_mean_{w}d",
                f"vol_ratio_{w}d",
                f"vol_std_{w}d",
            ]
        )

    # Risk-adjusted momentum & reversal contrast (short vs 15d)
    new_cols["ret_sharpe_5d"] = (new_cols["ret_sum_5d"] / (new_cols["ret_std_5d"] + 1e-4)).astype(np.float32)
    new_cols["ret_sharpe_15d"] = (new_cols["ret_sum_15d"] / (new_cols["ret_std_15d"] + 1e-4)).astype(np.float32)
    new_cols["ret_accel_3_15"] = (new_cols["ret_sum_3d"] / 3.0 - new_cols["ret_sum_15d"] / 15.0).astype(np.float32)
    new_cols["ret_lag1"] = g["ret_1d"].shift(1).fillna(0.0).astype(np.float32)
    new_cols["ret_lag2"] = g["ret_1d"].shift(2).fillna(0.0).astype(np.float32)

    # Price-volume correlation over 10d and 15d (classic A-share alpha)
    xy = (df["ret_1d"] * df["log_vol"]).groupby(df["clean_ticker"], sort=False)
    x2 = (df["ret_1d"] ** 2).groupby(df["clean_ticker"], sort=False)
    y2 = (df["log_vol"] ** 2).groupby(df["clean_ticker"], sort=False)
    for w in (10, 15):
        mx = g["ret_1d"].transform(lambda s: s.rolling(w, min_periods=3).mean())
        my = g["log_vol"].transform(lambda s: s.rolling(w, min_periods=3).mean())
        mxy = xy.transform(lambda s: s.rolling(w, min_periods=3).mean())
        mx2 = x2.transform(lambda s: s.rolling(w, min_periods=3).mean())
        my2 = y2.transform(lambda s: s.rolling(w, min_periods=3).mean())
        cov = mxy - mx * my
        vx = np.clip(mx2 - mx ** 2, 0.0, None)
        vy = np.clip(my2 - my ** 2, 0.0, None)
        corr = cov / (np.sqrt(vx * vy) + 1e-6)
        new_cols[f"pv_corr_{w}d"] = corr.fillna(0.0).clip(-1.0, 1.0).astype(np.float32)
        price_feats.append(f"pv_corr_{w}d")

    # Price position relative to 15-day high/low
    high_15 = g["high"].transform(lambda s: s.rolling(15, min_periods=1).max())
    low_15 = g["low"].transform(lambda s: s.rolling(15, min_periods=1).min())
    new_cols["pos_in_15d_range"] = ((df["close"] - low_15) / (high_15 - low_15 + eps)).astype(np.float32)
    new_cols["dist_from_15d_high"] = np.log((df["close"] + eps) / (high_15 + eps)).astype(np.float32)
    price_feats.extend(
        [
            "ret_sharpe_5d",
            "ret_sharpe_15d",
            "ret_accel_3_15",
            "ret_lag1",
            "ret_lag2",
            "pos_in_15d_range",
            "dist_from_15d_high",
        ]
    )

    # --- 4. News 15-day rolling & shock features ---
    for w in (3, 5, 15):
        new_cols[f"news_cnt_sum_{w}d"] = np.log1p(
            g["news_cnt"].transform(lambda s: s.rolling(w, min_periods=1).sum())
        ).astype(np.float32)
        new_cols[f"news_wsent_sum_{w}d"] = g["news_wsent_sum"].transform(
            lambda s: s.rolling(w, min_periods=1).sum()
        ).astype(np.float32)
        new_cols[f"news_wsent_mean_{w}d"] = g["news_wsent_mean"].transform(
            lambda s: s.rolling(w, min_periods=1).mean()
        ).astype(np.float32)
        news_feats.extend([f"news_cnt_sum_{w}d", f"news_wsent_sum_{w}d", f"news_wsent_mean_{w}d"])

    news_ma15 = g["news_cnt"].transform(lambda s: s.rolling(15, min_periods=1).mean())
    new_cols["news_attn_shock"] = np.log1p(df["news_cnt"] / (news_ma15 + 0.5)).astype(np.float32)
    new_cols["news_sent_shock"] = (df["news_wsent_mean"] - new_cols["news_wsent_mean_15d"]).astype(np.float32)
    new_cols["news_ret_interact"] = (df["news_wsent_mean"] * (-df["intraday_ret"])).astype(np.float32)
    news_feats.extend(["news_attn_shock", "news_sent_shock", "news_ret_interact"])

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    # --- 5. Cross-sectional z-score normalization of key features (same day t, zero leakage) ---
    cs_price_base = [
        "ret_1d",
        "ret_sum_3d",
        "ret_sum_5d",
        "ret_sum_15d",
        "intraday_ret",
        "overnight_ret",
        "close_to_vwap",
        "hl_range",
        "ret_std_5d",
        "ret_std_15d",
        "vol_ratio_5d",
        "vol_ratio_15d",
        "log_amount",
        "pos_in_15d_range",
    ]
    cs_news_base = [
        "log_news_cnt",
        "news_wsent_mean",
        "news_wsent_sum_5d",
        "news_attn_shock",
    ]
    cs_p_df = _cs_zscore(df, cs_price_base)
    cs_n_df = _cs_zscore(df, cs_news_base)
    df = pd.concat([df, cs_p_df, cs_n_df], axis=1)
    price_feats.extend(list(cs_p_df.columns))
    news_feats.extend(list(cs_n_df.columns))

    # --- 6. Optional leak-free Chinese NLP Text Alpha features (if cached) ---
    nlp_path = CACHE_DIR / "daily_news_nlp_v2.parquet"
    if nlp_path.exists():
        nlp_df = pd.read_parquet(nlp_path)
        nlp_df["clean_ticker"] = nlp_df["clean_ticker"].astype(str).str.zfill(6)
        nlp_df["date"] = pd.to_datetime(nlp_df["date"], utc=True).dt.as_unit("ns").dt.tz_convert("Asia/Shanghai")
        df = df.merge(nlp_df, on=["clean_ticker", "date"], how="left")
        nlp_fill = [
            "news_unique_cnt",
            "news_highrel_cnt",
            "news_highrel_sent",
            "news_text_alpha",
            "news_text_alpha_reg",
            "news_text_alpha_abs",
            "news_event_alpha_deid",
            "ev_earnings_pos",
            "ev_earnings_neg",
            "ev_buyback_div",
            "ev_reduce_pledge",
            "ev_risk_reg",
            "ev_order_deal",
            "ev_adr_hk",
            "ev_broker_noise",
        ]
        nlp_new = {}
        for c in nlp_fill:
            if c in df.columns:
                df[c] = df[c].fillna(0.0).astype(np.float32)
        nlp_new["news_unique_cnt_log"] = np.log1p(df["news_unique_cnt"]).astype(np.float32)
        nlp_new["news_highrel_cnt_log"] = np.log1p(df["news_highrel_cnt"]).astype(np.float32)
        g_nlp = df.groupby("clean_ticker", sort=False)
        for w in (3, 5, 15):
            nlp_new[f"news_text_alpha_reg_{w}d"] = g_nlp["news_text_alpha_reg"].transform(
                lambda s: s.rolling(w, min_periods=1).mean()
            ).astype(np.float32)
            nlp_new[f"news_event_deid_{w}d"] = g_nlp["news_event_alpha_deid"].transform(
                lambda s: s.rolling(w, min_periods=1).mean()
            ).astype(np.float32)
            nlp_new[f"news_highrel_sent_{w}d"] = g_nlp["news_highrel_sent"].transform(
                lambda s: s.rolling(w, min_periods=1).sum()
            ).astype(np.float32)
        df = pd.concat([df, pd.DataFrame(nlp_new, index=df.index)], axis=1)
        cs_nlp = _cs_zscore(
            df,
            [
                "news_text_alpha_reg",
                "news_text_alpha_reg_5d",
                "news_text_alpha_reg_15d",
                "news_event_alpha_deid",
                "news_event_deid_5d",
                "news_highrel_sent_5d",
            ],
        )
        df = pd.concat([df, cs_nlp], axis=1)

    # --- 7. Optional Pretrained Chinese Transformer (BAAI/bge-small-zh-v1.5) News features ---
    bge_path = CACHE_DIR / "daily_news_bge_v2.parquet"
    if bge_path.exists():
        bge_df = pd.read_parquet(bge_path)
        bge_df["clean_ticker"] = bge_df["clean_ticker"].astype(str).str.zfill(6)
        bge_df["date"] = pd.to_datetime(bge_df["date"], utc=True).dt.as_unit("ns").dt.tz_convert("Asia/Shanghai")
        df = df.merge(bge_df, on=["clean_ticker", "date"], how="left")
        bge_fill = [
            "bge_novelty",
            "bge_rel",
            "bge_alpha_raw",
            "bge_alpha_innov",
            "bge_alpha_innov_abs",
        ] + [f"bge_pca_{k}" for k in range(8)]
        for c in bge_fill:
            if c in df.columns:
                df[c] = df[c].fillna(0.0).astype(np.float32)
        g_bge = df.groupby("clean_ticker", sort=False)
        bge_new = {}
        for w in (3, 5, 15):
            bge_new[f"bge_alpha_raw_{w}d"] = g_bge["bge_alpha_raw"].transform(
                lambda s: s.rolling(w, min_periods=1).mean()
            ).astype(np.float32)
            bge_new[f"bge_alpha_innov_{w}d"] = g_bge["bge_alpha_innov"].transform(
                lambda s: s.rolling(w, min_periods=1).mean()
            ).astype(np.float32)
            bge_new[f"bge_novelty_{w}d"] = g_bge["bge_novelty"].transform(
                lambda s: s.rolling(w, min_periods=1).mean()
            ).astype(np.float32)
        df = pd.concat([df, pd.DataFrame(bge_new, index=df.index)], axis=1)
        cs_bge = _cs_zscore(
            df,
            [
                "bge_alpha_raw",
                "bge_alpha_raw_5d",
                "bge_alpha_innov",
                "bge_alpha_innov_5d",
                "bge_novelty",
                "bge_novelty_5d",
            ],
        )
        df = pd.concat([df, cs_bge], axis=1)

    return df, price_feats, news_feats
