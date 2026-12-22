"""Bio-MSA-Inspired Dual Historical Retrieval & Risk-Aware Magnitude Calibration.

Strictly causal (<=15 trading days, <=15:00 CST news cutoff, zero future leakage) module implementing:
  1. Peer-Stock Graph Retrieval:
     Builds a Top-K return-correlation graph strictly on historical training days (combining 1d and 5d
     cross-sectionally demeaned return correlations), extracts peer-expected trajectories & peer-relative
     divergences across price, volatility, liquidity, and causal news channels, and trains a 15-day-purged
     Out-of-Fold Decomposed (Overnight + Intraday) Peer-Relative Specialist.
  2. Historical Event Analog Retrieval:
     Classifies stock-days into 8 board-aware A-share microstructure archetypes (10% Main Board vs 20%
     ChiNext/STAR Market): Sealed Limit-Up, Broken Limit-Up (炸板), Sealed Limit-Down, Broken Limit-Down (翘板),
     Large Surge, Large Drop, Normal Up, and Normal Down (filtering out raw `adj` single-day glitches >25%).
     Matches each query's 24-dim multi-scale state vector (15d trajectory, K-line shape, volume dynamics,
     peer deviation, market regime, and <=15:00 news) against strictly historical bank exemplars (purged by
     >15 trading days in-sample) via temperature-scaled cosine kernel weighting.
  3. Risk & Magnitude Calibration:
     Combines the parametric base ranking signal, peer-retrieval specialist, peer-graph score propagation,
     volatility-conditioned dispersion scaling, and event-gated cross-sectional analog return estimates,
     fitted strictly on clean historical training rows (zero validation/test target leakage).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


EVENT_BUCKET_NAMES: Dict[int, str] = {
    0: "LU_Sealed (封死涨停)",
    1: "LU_Broken (触板回落/炸板)",
    2: "LD_Sealed (封死跌停)",
    3: "LD_Broken (触跌停拉起/翘板)",
    4: "Large_Surge (大幅上涨)",
    5: "Large_Drop (大幅下跌)",
    6: "Normal_Up (常态偏强)",
    7: "Normal_Down (常态偏弱)",
}

PEER_SOURCE_COLS: List[str] = [
    "ret_1d",
    "ret_sum_3d",
    "ret_sum_5d",
    "ret_sum_10d",
    "ret_sum_15d",
    "intraday_ret",
    "overnight_ret",
    "close_to_vwap",
    "close_pos",
    "hl_range",
    "ret_std_5d",
    "ret_std_15d",
    "vol_ratio_5d",
    "log_amount",
    "amihud_illiq",
    "parkinson_vol",
    "news_wsent_mean",
    "news_wsent_sum_5d",
    "news_attn_shock",
]


def cs_zscore_array(dates_arr: np.ndarray, values: np.ndarray, clip: float = 5.0) -> np.ndarray:
    """Fast per-day cross-sectional z-score (strictly same-day t, zero temporal leakage)."""
    s = pd.Series(np.asarray(values, dtype=np.float64))
    g = s.groupby(dates_arr, sort=False)
    mean = g.transform("mean").to_numpy()
    std = g.transform("std").replace(0.0, np.nan).to_numpy()
    z = np.nan_to_num((s.to_numpy() - mean) / (std + 1e-8), nan=0.0)
    if clip > 0:
        z = np.clip(z, -clip, clip)
    return z


def classify_ashare_microstructure_events(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Classify each stock-day into 8 board-aware A-share event archetypes using strictly day-t OHLC.

    Returns
    -------
    bucket : np.ndarray of int32, shape [N_rows]
        Bucket ID in 0..7.
    is_adj_glitch : np.ndarray of bool, shape [N_rows]
        True when single-day `close_return` exceeds physical +/-25% regular limit (corrupted `adj` row).
    """
    is_20pct = df["clean_ticker"].astype(str).str.startswith(("300", "301", "688")).to_numpy()
    lim = np.where(is_20pct, 0.195, 0.095)

    cr_raw = df["close_return"].fillna(0.0).to_numpy(dtype=np.float64)
    is_adj_glitch = np.abs(cr_raw) > 0.25
    cr = np.where(is_adj_glitch, 0.0, cr_raw)

    close_arr = df["close"].to_numpy(dtype=np.float64)
    high_arr = df["high"].to_numpy(dtype=np.float64)
    low_arr = df["low"].to_numpy(dtype=np.float64)
    prev_c = close_arr / np.clip(1.0 + cr, 0.05, 10.0)

    hi_ret = np.where(is_adj_glitch, 0.0, high_arr / (prev_c + 1e-8) - 1.0)
    lo_ret = np.where(is_adj_glitch, 0.0, low_arr / (prev_c + 1e-8) - 1.0)

    lu_sealed = (cr >= lim) & ((high_arr - close_arr) / (close_arr + 1e-8) < 0.005)
    lu_broken = (hi_ret >= 0.98 * lim) & (~lu_sealed)
    ld_sealed = (cr <= -lim) & ((close_arr - low_arr) / (close_arr + 1e-8) < 0.005)
    ld_broken = (lo_ret <= -0.98 * lim) & (~ld_sealed)

    rem = (~lu_sealed) & (~lu_broken) & (~ld_sealed) & (~ld_broken)
    big_up = rem & (cr >= 0.45 * lim)
    big_dn = rem & (cr <= -0.45 * lim)
    norm_up = rem & (~big_up) & (~big_dn) & (cr >= 0.0)

    bucket = np.full(len(df), 7, dtype=np.int32)
    bucket[norm_up] = 6
    bucket[big_dn] = 5
    bucket[big_up] = 4
    bucket[ld_broken] = 3
    bucket[ld_sealed] = 2
    bucket[lu_broken] = 1
    bucket[lu_sealed] = 0
    return bucket, is_adj_glitch


def build_peer_correlation_graph(
    df_sorted: pd.DataFrame,
    fit_day_mask: np.ndarray,
    T: int,
    N: int,
    k_peers: int = 12,
) -> np.ndarray:
    """Build row-normalized [N, N] Top-K peer graph strictly from `fit_day_mask` trading days."""
    r1 = np.clip(df_sorted["ret_1d"].fillna(0.0).to_numpy(dtype=np.float64), -0.23, 0.23).reshape(T, N)
    r5 = np.clip(df_sorted["ret_sum_5d"].fillna(0.0).to_numpy(dtype=np.float64), -0.50, 0.50).reshape(T, N)

    r1_tr = r1[fit_day_mask]
    r5_tr = r5[fit_day_mask]

    c1_cs = np.nan_to_num(np.corrcoef((r1_tr - r1_tr.mean(axis=1, keepdims=True)).T), nan=0.0)
    c5_cs = np.nan_to_num(np.corrcoef((r5_tr - r5_tr.mean(axis=1, keepdims=True)).T), nan=0.0)
    c1_raw = np.nan_to_num(np.corrcoef(r1_tr.T), nan=0.0)
    corr = 0.55 * c1_cs + 0.25 * c5_cs + 0.20 * c1_raw
    np.fill_diagonal(corr, -9.0)

    W_peer = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        top_k = np.argsort(corr[i])[-k_peers:]
        w = np.clip(corr[i, top_k], 0.0, None) ** 2
        if w.sum() < 1e-8:
            w = np.ones(k_peers, dtype=np.float64)
        W_peer[i, top_k] = (w / w.sum()).astype(np.float32)
    return W_peer


@dataclass
class DualRetrievalSignals:
    """Container for strictly causal retrieval branch signals aligned 1-to-1 with `df_sorted`."""

    W_peer: np.ndarray              # [N, N] peer graph
    event_bucket: np.ndarray        # [T*N] int32 bucket 0..7
    peer_specialist_z: np.ndarray   # [T*N] cross-sectionally standardized peer-relative rank signal
    ev_ret_tot: np.ndarray          # [T*N] raw historical analog return estimate
    ev_ret_cs: np.ndarray           # [T*N] demeaned historical analog cross-sectional return estimate
    ev_cs_gated: np.ndarray         # [T*N] event-intensity-gated & demeaned cross-sectional return estimate
    ev_win_rate: np.ndarray         # [T*N] historical analog positive-return probability
    ev_analog_std: np.ndarray       # [T*N] historical analog conditional return dispersion
    vol_rel: np.ndarray             # [T*N] relative 15-day stock return volatility vs fit-set mean


def compute_dual_retrieval_signals(
    df_sorted: pd.DataFrame,
    fit_row_mask: np.ndarray,
    target_col: str = "target_log_ret",
    k_peers: int = 12,
    kernel_temp: float = 6.0,
    max_normal_bank: int = 16000,
    purge_days: int = 15,
    seed: int = 42,
) -> DualRetrievalSignals:
    """Compute Peer-Stock Graph & Historical Event Analog Retrieval signals strictly from `fit_row_mask`.

    Parameters
    ----------
    df_sorted : pd.DataFrame
        Panel sorted deterministically by `(date, clean_ticker)` so shape is `[T * N, ...]`.
    fit_row_mask : np.ndarray of bool
        Strictly historical valid training rows (e.g., `split == 'train'` in Static mode, or purged
        expanding `train + val` in Walk-Forward mode). ZERO future/test targets are ever accessed.
    target_col : str
        Target column used ONLY on `fit_row_mask` rows (`target_log_ret` or `wf_target_log_ret`).
    """
    dates = sorted(df_sorted["date"].unique())
    tickers = sorted(df_sorted["clean_ticker"].unique())
    T, N = len(dates), len(tickers)
    assert len(df_sorted) == T * N, f"Expected T*N={T*N} rows, got {len(df_sorted)}"

    date_to_idx = {d: i for i, d in enumerate(dates)}
    day_idx_all = df_sorted["date"].map(date_to_idx).to_numpy(dtype=np.int32)
    dates_arr = df_sorted["date"].to_numpy()

    fit_mat = fit_row_mask.reshape(T, N)
    fit_day_mask = fit_mat.sum(axis=1) >= 10

    # 1. Build Peer Correlation Graph strictly on `fit_day_mask`
    W_peer = build_peer_correlation_graph(df_sorted, fit_day_mask, T=T, N=N, k_peers=k_peers)

    avail_peer_cols = [c for c in PEER_SOURCE_COLS if c in df_sorted.columns]
    peer_feats: Dict[str, np.ndarray] = {}
    for c in avail_peer_cols:
        mat = np.clip(df_sorted[c].fillna(0.0).to_numpy(dtype=np.float32), -10.0, 10.0).reshape(T, N)
        p_exp = (mat @ W_peer.T).reshape(-1)
        p_diff = mat.reshape(-1) - p_exp
        peer_feats[f"p_exp_{c}"] = p_exp
        peer_feats[f"p_diff_{c}"] = p_diff
        peer_feats[f"p_diff_{c}_csz"] = cs_zscore_array(dates_arr, p_diff).astype(np.float32)

    r1_mat = np.clip(df_sorted["ret_1d"].fillna(0.0).to_numpy(dtype=np.float32), -0.23, 0.23).reshape(T, N)
    pm = r1_mat @ W_peer.T
    pv = (r1_mat ** 2) @ W_peer.T - pm ** 2
    peer_feats["p_disp_ret_1d"] = np.sqrt(np.clip(pv, 0.0, None)).reshape(-1)

    X_peer = np.column_stack(list(peer_feats.values())).astype(np.float32)
    X_peer = np.nan_to_num(X_peer, nan=0.0, posinf=0.0, neginf=0.0)

    # Fit 5-fold 15-day-purged OOF Peer-Relative Specialist predicting CS-Rank strictly inside `fit_row_mask`
    # Rows outside the training mask may contain unreleased future labels.
    y_raw = np.zeros(len(df_sorted), dtype=np.float64)
    y_raw[fit_row_mask] = df_sorted.loc[fit_row_mask, target_col].to_numpy(dtype=np.float64)
    y_csrank = ((pd.Series(y_raw).groupby(dates_arr, sort=False).rank(pct=True) - 0.5) * 2.0).fillna(0.0).to_numpy(dtype=np.float64)

    fit_unique_days = np.unique(day_idx_all[fit_row_mask])
    folds = np.array_split(fit_unique_days, 5)
    oof_peer = np.zeros(len(df_sorted), dtype=np.float64)

    for f_days in folds:
        in_val = fit_row_mask & np.isin(day_idx_all, f_days)
        f_min, f_max = int(f_days.min()), int(f_days.max())
        in_tr = fit_row_mask & ((day_idx_all < f_min - purge_days) | (day_idx_all > f_max + purge_days))
        sc = StandardScaler().fit(X_peer[in_tr])
        m = Ridge(alpha=6000.0, random_state=seed).fit(
            np.clip(sc.transform(X_peer[in_tr]), -5.0, 5.0),
            y_csrank[in_tr],
        )
        oof_peer[in_val] = m.predict(np.clip(sc.transform(X_peer[in_val]), -5.0, 5.0))

    sc_full = StandardScaler().fit(X_peer[fit_row_mask])
    m_full = Ridge(alpha=6000.0, random_state=seed).fit(
        np.clip(sc_full.transform(X_peer[fit_row_mask]), -5.0, 5.0),
        y_csrank[fit_row_mask],
    )
    non_fit = ~fit_row_mask
    if non_fit.any():
        oof_peer[non_fit] = m_full.predict(np.clip(sc_full.transform(X_peer[non_fit]), -5.0, 5.0))
    peer_specialist_z = cs_zscore_array(dates_arr, oof_peer)

    # 2. Board-Aware Event Taxonomy & Multi-Scale State Descriptor Z
    bucket, is_adj_glitch = classify_ashare_microstructure_events(df_sorted)

    gd = df_sorted.groupby("date", sort=False)
    mkt_ret_1d = gd["ret_1d"].transform("mean").to_numpy(dtype=np.float32)
    mkt_ret_5d = gd["ret_sum_5d"].transform("mean").to_numpy(dtype=np.float32)
    mkt_disp_1d = gd["ret_1d"].transform("std").fillna(0.0).to_numpy(dtype=np.float32)
    mkt_breadth = (df_sorted["ret_1d"] > 0).groupby(dates_arr, sort=False).transform("mean").to_numpy(dtype=np.float32)

    base_desc_names = [
        "ret_1d", "ret_sum_3d", "ret_sum_5d", "ret_sum_15d",
        "intraday_ret", "overnight_ret", "close_pos", "upper_shadow", "lower_shadow",
        "close_to_vwap", "hl_range", "vol_ratio_5d", "log_amount_csz", "ret_std_15d",
        "log_news_cnt", "news_wsent_mean", "news_wsent_sum_5d",
    ]
    desc_arrays = [df_sorted[c].fillna(0.0).to_numpy(dtype=np.float32) for c in base_desc_names]
    desc_arrays.extend([
        peer_feats["p_diff_ret_1d"],
        peer_feats["p_diff_ret_sum_5d"],
        peer_feats["p_diff_close_to_vwap"],
        mkt_ret_1d,
        mkt_ret_5d,
        mkt_disp_1d,
        mkt_breadth,
    ])
    Z_raw = np.column_stack(desc_arrays).astype(np.float32)
    Z_raw = np.nan_to_num(Z_raw, nan=0.0, posinf=0.0, neginf=0.0)

    # Filter corrupted `adj` glitches (>23% log return) from historical memory bank
    clean_bank_mask = fit_row_mask & (np.abs(y_raw) <= 0.23) & (~is_adj_glitch)
    Z_scaled = np.clip(StandardScaler().fit(Z_raw[clean_bank_mask]).transform(Z_raw), -5.0, 5.0).astype(np.float32)
    Z_norm = Z_scaled / (np.linalg.norm(Z_scaled, axis=1, keepdims=True) + 1e-8)

    y_clean_f32 = np.clip(y_raw, -0.23, 0.23).astype(np.float32)
    day_mean_clean = pd.Series(y_clean_f32).groupby(dates_arr, sort=False).transform("mean").to_numpy(dtype=np.float32)
    y_cs_f32 = y_clean_f32 - day_mean_clean

    ev_ret_tot = np.zeros(len(df_sorted), dtype=np.float64)
    ev_ret_cs = np.zeros(len(df_sorted), dtype=np.float64)
    ev_win = np.zeros(len(df_sorted), dtype=np.float64)
    ev_std = np.zeros(len(df_sorted), dtype=np.float64)

    for b_id in range(8):
        bm = clean_bank_mask & (bucket == b_id)
        bi = np.where(bm)[0]
        if len(bi) == 0:
            continue
        if len(bi) > max_normal_bank:
            rng = np.random.RandomState(seed + b_id)
            bi = np.sort(rng.choice(bi, size=max_normal_bank, replace=False))

        ZB_t = torch.from_numpy(Z_norm[bi])
        yt_t = torch.from_numpy(y_clean_f32[bi])
        yc_t = torch.from_numpy(y_cs_f32[bi])
        dB_t = torch.from_numpy(day_idx_all[bi])

        # The bucket prior must exclude the same +/- purge_days as its neighbours.
        def purged_sums(values):
            daily = np.bincount(day_idx_all[bm], weights=values[bm], minlength=T)
            prefix = np.r_[0.,daily.cumsum()]
            lo = np.maximum(0, np.arange(T)-purge_days)
            hi = np.minimum(T, np.arange(T)+purge_days+1)
            return prefix[-1] - (prefix[hi]-prefix[lo])
        denom = np.maximum(purged_sums(np.ones(len(bucket))),1.)
        priors = [torch.tensor(purged_sums(v)/denom, dtype=torch.float32)
                  for v in (y_clean_f32,y_cs_f32)]

        qi_all = np.where(bucket == b_id)[0]
        top_m = min(80 if b_id < 6 else 180, max(16, len(bi) // 3), len(bi))

        for start in range(0, len(qi_all), 4096):
            qi = qi_all[start : start + 4096]
            sim = torch.from_numpy(Z_norm[qi]) @ ZB_t.T
            sim.masked_fill_((torch.from_numpy(day_idx_all[qi]).unsqueeze(1) - dB_t.unsqueeze(0)).abs() <= purge_days, -9.0)

            st, it = torch.topk(sim, k=top_m, dim=1)
            valid_k = (st > -5.0).float()
            w = torch.exp(torch.clamp(st * kernel_temp, -20.0, 20.0)) * valid_k
            wn = w / (w.sum(dim=1, keepdim=True) + 1e-8)

            yt_top = yt_t[it]
            yc_top = yc_t[it]
            prior_tot, prior_cs = [v[day_idx_all[qi]] for v in priors]
            rt = 0.85 * (wn * yt_top).sum(dim=1) + 0.15 * prior_tot
            rc = 0.85 * (wn * yc_top).sum(dim=1) + 0.15 * prior_cs
            rw = (wn * (yt_top > 0.0).float()).sum(dim=1)
            rs = torch.sqrt((wn * (yt_top - rt.unsqueeze(1)) ** 2).sum(dim=1) + 1e-8)

            ev_ret_tot[qi] = rt.numpy()
            ev_ret_cs[qi] = rc.numpy()
            ev_win[qi] = rw.numpy()
            ev_std[qi] = rs.numpy()

    # Event-intensity gate: full weight on censored limit events (0..3), moderate on large surges/drops (4..5),
    # gentle residual on normal flow (6..7) so parametric backbone dominates quiet cross-sections.
    is_limit_ev = bucket <= 3
    is_tail_ev = (bucket >= 4) & (bucket <= 5)
    gate_ev = np.where(is_limit_ev, 1.0, np.where(is_tail_ev, 0.35, 0.08))
    ev_cs_raw = gate_ev * ev_ret_cs
    ev_cs_gated = ev_cs_raw - pd.Series(ev_cs_raw).groupby(dates_arr, sort=False).transform("mean").to_numpy()

    vol_s = np.clip(df_sorted["ret_std_15d"].fillna(0.02).to_numpy(dtype=np.float64), 0.008, 0.055)
    vol_rel = vol_s / float(np.mean(vol_s[clean_bank_mask]))

    return DualRetrievalSignals(
        W_peer=W_peer,
        event_bucket=bucket,
        peer_specialist_z=peer_specialist_z,
        ev_ret_tot=ev_ret_tot,
        ev_ret_cs=ev_ret_cs,
        ev_cs_gated=ev_cs_gated,
        ev_win_rate=ev_win,
        ev_analog_std=ev_std,
        vol_rel=vol_rel,
    )


def calibrate_and_fuse_retrieval(
    base_pred: np.ndarray,
    signals: DualRetrievalSignals,
    dates_arr: np.ndarray,
    fit_row_mask: np.ndarray,
    y_target_raw: np.ndarray,
    T: int,
    N: int,
    use_peer: bool = True,
    use_event: bool = True,
    use_vol_risk: bool = True,
    peer_spec_weight: float = 0.09,
    peer_prop_weight: float = 0.05,
    oos_base_shrink: float = 0.75,
    oos_event_shrink: float = 0.85,
    ridge_alpha: float = 5000.0,
) -> np.ndarray:
    """Fuse parametric base predictions with Peer-Stock & Historical Event Retrieval under Risk/Mag Calibration.

    All linear return-scale coefficients are fitted strictly on `fit_row_mask` (with physical `[-0.23, 0.23]`
    target clipping so raw `adj` glitches in historical data cannot distort slope estimation).
    """
    p_base_z = cs_zscore_array(dates_arr, base_pred)

    if use_peer:
        p_mat = p_base_z.astype(np.float32).reshape(T, N)
        p_prop_z = cs_zscore_array(dates_arr, (p_mat @ signals.W_peer.T).reshape(-1))
        w_base = 1.0 - peer_spec_weight - peer_prop_weight
        rank_z = cs_zscore_array(
            dates_arr,
            w_base * p_base_z + peer_spec_weight * signals.peer_specialist_z + peer_prop_weight * p_prop_z,
        )
    else:
        rank_z = p_base_z

    if use_vol_risk:
        scaled_rank = oos_base_shrink * rank_z * (0.65 + 0.35 * signals.vol_rel)
    else:
        scaled_rank = oos_base_shrink * rank_z

    design_cols = [scaled_rank]
    if use_event:
        design_cols.append(oos_event_shrink * signals.ev_cs_gated)

    X = np.column_stack(design_cols).astype(np.float64)
    clean_fit = fit_row_mask & (np.abs(y_target_raw) <= 0.23)
    y_clean = np.clip(y_target_raw, -0.23, 0.23)

    sc = StandardScaler(with_mean=False).fit(X[clean_fit])
    Xs = sc.transform(X)
    reg = Ridge(alpha=ridge_alpha, fit_intercept=False).fit(Xs[clean_fit], y_clean[clean_fit])
    return (Xs @ reg.coef_).astype(np.float64)
