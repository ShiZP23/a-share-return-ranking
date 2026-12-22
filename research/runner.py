"""Unified, leak-free, multi-seed experiment runner with shared data cache & Test-Vault isolation."""
from __future__ import annotations

import datetime as dt
import json
import random
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.stats import norm, rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.config import LOOKBACK_DAYS, SPLIT_NAMES
from src.data import load_prices
from src.features import BGE_DAILY_COLS, FIN_PRIOR_DAILY_COLS, NEWS_DAILY_COLS, NLP_DAILY_COLS, PRICE_DAILY_COLS, build_feature_panel
from src.losses import (
    combined_ic_mse_loss,
    combined_ic_rank_mse_loss,
    cross_sectional_ic_loss,
    listnet_loss,
    masked_mse_loss,
    pairwise_ranking_loss,
)
from src.metrics import compute_daily_metrics
from src.retrieval import DualRetrievalSignals, calibrate_and_fuse_retrieval, compute_dual_retrieval_signals

from .models_nn import build_nn_model
from .registry import ExperimentRegistry
from .schemas import ExperimentRecord, ExperimentSpec


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def fit_affine_calibration(pred_train: np.ndarray, y_train: np.ndarray) -> Tuple[float, float]:
    p = pred_train.astype(np.float64)
    y = y_train.astype(np.float64)
    var = float(np.var(p))
    if var < 1e-12:
        return 0.0, float(np.mean(y))
    a = float(np.cov(p, y, ddof=0)[0, 1] / var)
    b = float(np.mean(y) - a * np.mean(p))
    return a, b


def make_target_series(df: pd.DataFrame, target_mode: str) -> pd.Series:
    """Create training target strictly per trading day (no cross-day leakage)."""
    if target_mode == "raw":
        return df["target_log_ret"].fillna(0.0)
    grp = df.groupby("date", sort=False)["target_log_ret"]
    if target_mode == "csz":
        mean = grp.transform("mean")
        std = grp.transform("std").replace(0.0, np.nan)
        return ((df["target_log_ret"] - mean) / (std + 1e-8)).clip(-4.0, 4.0).fillna(0.0)
    if target_mode == "csrank":
        # Uniform rank in [-1, 1] per trading day — directly aligns L2 loss with Spearman Rank-IC
        r = grp.rank(pct=True)
        return ((r - 0.5) * 2.0).fillna(0.0)
    raise ValueError(f"Unknown target_mode: {target_mode}")


def _cs_rank_gauss_2d(mat: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Map each day's cross-section [T, N] to exact standard normal quantiles (zero temporal leakage)."""
    T, N = mat.shape
    out = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        if valid_mask is not None:
            mk = valid_mask[t] > 0.5
            k = int(mk.sum())
            if k < 5:
                continue
            r = rankdata(mat[t, mk], method="average")
            u = (r - 0.5) / float(k)
            out[t, mk] = norm.ppf(np.clip(u, 1e-4, 1.0 - 1e-4)).astype(np.float32)
        else:
            r = rankdata(mat[t], method="average")
            u = (r - 0.5) / float(N)
            out[t] = norm.ppf(np.clip(u, 1e-4, 1.0 - 1e-4)).astype(np.float32)
    return out


class SharedDatasetCache:
    """Loads prices, news & features ONCE per research loop session to keep iterations blazing fast."""

    def __init__(self) -> None:
        print("[DataCache] Loading prices & <=15-day causal feature panel...", flush=True)
        prices = load_prices()
        df, price_feats, news_feats = build_feature_panel(prices, use_news_cache=True)

        # Enforce full 15-day history warm-up on the start of train
        all_dates = sorted(df["date"].unique())
        warmup_cutoff = all_dates[LOOKBACK_DAYS - 1]
        df.loc[df["date"] < warmup_cutoff, "is_valid_target"] = False

        # Sort deterministically by (date, clean_ticker) so tabular & tensor views align 1-to-1
        df = df.sort_values(["date", "clean_ticker"]).reset_index(drop=True)

        self.df = df
        self.price_feats = price_feats
        self.news_feats = news_feats
        self.all_feats = price_feats + news_feats
        self.dates = sorted(df["date"].unique())
        self.tickers = sorted(df["clean_ticker"].unique())
        self._tensor_cache: Dict[str, Dict[str, object]] = {}
        self._retrieval_cache: Optional[DualRetrievalSignals] = None
        print(
            f"[DataCache] Ready: {len(self.dates)} dates × {len(self.tickers)} tickers | "
            f"price_feats={len(price_feats)}, news_feats={len(news_feats)}",
            flush=True,
        )

    def get_tabular_features(self, feature_set: str) -> List[str]:
        if feature_set == "price":
            return self.price_feats
        if feature_set == "price_news":
            return self.all_feats
        if feature_set == "price_nlp":
            nlp_cols = [
                c
                for c in (
                    NLP_DAILY_COLS
                    + [
                        "news_text_alpha_reg_3d",
                        "news_text_alpha_reg_5d",
                        "news_text_alpha_reg_15d",
                        "news_event_deid_3d",
                        "news_event_deid_5d",
                        "news_event_deid_15d",
                        "news_highrel_sent_3d",
                        "news_highrel_sent_5d",
                        "news_highrel_sent_15d",
                        "news_text_alpha_reg_csz",
                        "news_text_alpha_reg_5d_csz",
                        "news_text_alpha_reg_15d_csz",
                        "news_event_alpha_deid_csz",
                        "news_event_deid_5d_csz",
                        "news_highrel_sent_5d_csz",
                    ]
                )
                if c in self.df.columns
            ]
            return self.price_feats + nlp_cols
        if feature_set == "price_bge":
            bge_cols = [
                c
                for c in (
                    BGE_DAILY_COLS
                    + [
                        "bge_alpha_raw_3d",
                        "bge_alpha_raw_5d",
                        "bge_alpha_raw_15d",
                        "bge_alpha_innov_3d",
                        "bge_alpha_innov_5d",
                        "bge_alpha_innov_15d",
                        "bge_novelty_3d",
                        "bge_novelty_5d",
                        "bge_novelty_15d",
                        "bge_alpha_raw_csz",
                        "bge_alpha_raw_5d_csz",
                        "bge_alpha_innov_csz",
                        "bge_alpha_innov_5d_csz",
                        "bge_novelty_csz",
                        "bge_novelty_5d_csz",
                    ]
                )
                if c in self.df.columns
            ]
            return self.price_feats + bge_cols
        if feature_set == "price_csz_only":
            return [c for c in self.price_feats if c.endswith("_csz") or c in PRICE_DAILY_COLS]
        raise ValueError(f"Unknown tabular feature_set: {feature_set}")

    def get_sequence_tensor(self, feature_set: str, input_norm: str = "zscore") -> Dict[str, object]:
        cache_key = f"{feature_set}__{input_norm}"
        if cache_key in self._tensor_cache:
            return self._tensor_cache[cache_key]

        if feature_set == "price":
            seq_cols = list(PRICE_DAILY_COLS)
        elif feature_set == "price_priors":
            seq_cols = list(PRICE_DAILY_COLS) + list(FIN_PRIOR_DAILY_COLS)
        elif feature_set == "price_news":
            seq_cols = list(PRICE_DAILY_COLS) + list(NEWS_DAILY_COLS)
        elif feature_set == "price_nlp":
            seq_cols = list(PRICE_DAILY_COLS) + [c for c in NLP_DAILY_COLS if c in self.df.columns]
        elif feature_set == "price_bge":
            seq_cols = list(PRICE_DAILY_COLS) + [c for c in BGE_DAILY_COLS if c in self.df.columns]
        elif feature_set == "price_bge_compact":
            seq_cols = list(PRICE_DAILY_COLS) + [
                c
                for c in [
                    "bge_alpha_innov",
                    "bge_alpha_innov_abs",
                    "bge_novelty",
                    "bge_pca_0",
                    "bge_pca_1",
                    "bge_pca_2",
                    "bge_pca_3",
                ]
                if c in self.df.columns
            ]
        elif feature_set == "price_deid_news":
            seq_cols = list(PRICE_DAILY_COLS) + [
                c
                for c in [
                    "news_event_alpha_deid",
                    "news_highrel_cnt_log",
                    "news_highrel_sent",
                    "ev_earnings_pos",
                    "ev_earnings_neg",
                    "ev_buyback_div",
                    "ev_reduce_pledge",
                    "ev_risk_reg",
                    "ev_order_deal",
                ]
                if c in self.df.columns
            ]
        elif feature_set == "price_nlp_compact":
            seq_cols = list(PRICE_DAILY_COLS) + [
                c
                for c in [
                    "news_text_alpha_reg",
                    "news_event_alpha_deid",
                    "news_text_alpha_abs",
                    "news_highrel_cnt_log",
                    "news_highrel_sent",
                    "ev_earnings_pos",
                    "ev_earnings_neg",
                    "ev_reduce_pledge",
                ]
                if c in self.df.columns
            ]
        elif feature_set == "price_rich":
            # Daily base channels + selected multi-scale <=15d context channels
            seq_cols = list(PRICE_DAILY_COLS) + [
                "ret_sum_5d",
                "ret_std_5d",
                "hl_mean_5d",
                "vol_ratio_5d",
                "close_to_vwap_mean_5d",
                "pv_corr_10d",
                "pos_in_15d_range",
            ]
        elif feature_set == "price_rich_news":
            seq_cols = (
                list(PRICE_DAILY_COLS)
                + [
                    "ret_sum_5d",
                    "ret_std_5d",
                    "hl_mean_5d",
                    "vol_ratio_5d",
                    "close_to_vwap_mean_5d",
                    "pv_corr_10d",
                    "pos_in_15d_range",
                ]
                + list(NEWS_DAILY_COLS)
            )
        else:
            raise ValueError(f"Unknown sequence feature_set: {feature_set}")

        T, N, F = len(self.dates), len(self.tickers), len(seq_cols)
        X_raw = (
            self.df[seq_cols]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
            .reshape(T, N, F)
        )
        # Per-day cross-sectional normalization (strictly causal)
        if input_norm == "rank_gauss":
            X_norm = np.empty_like(X_raw, dtype=np.float32)
            for f_idx in range(F):
                X_norm[:, :, f_idx] = _cs_rank_gauss_2d(X_raw[:, :, f_idx])
        elif input_norm == "zscore":
            mean = X_raw.mean(axis=1, keepdims=True)
            std = X_raw.std(axis=1, keepdims=True)
            X_norm = np.clip((X_raw - mean) / (std + 1e-6), -5.0, 5.0).astype(np.float32)
        else:
            raise ValueError(f"Unknown input_norm: {input_norm}")

        y_raw = self.df["target_log_ret"].fillna(0.0).to_numpy(dtype=np.float32).reshape(T, N)
        valid_mat = self.df["is_valid_target"].to_numpy(dtype=np.float32).reshape(T, N)
        split_per_day = self.df["split"].to_numpy().reshape(T, N)[:, 0]

        # Strictly within-split decomposed (Overnight / Intraday) & multi-horizon (H=2, 3) target matrices
        tmp_t = self.df[["split", "clean_ticker", "date", "open", "close", "istrade"]].sort_values(["clean_ticker", "date"])
        grp_st = tmp_t.groupby(["split", "clean_ticker"], sort=False)
        n_open = grp_st["open"].shift(-1)
        n_close1 = grp_st["close"].shift(-1)
        n_close2 = grp_st["close"].shift(-2)
        n_close3 = grp_st["close"].shift(-3)
        n_tr2 = grp_st["istrade"].shift(-2)
        n_tr3 = grp_st["istrade"].shift(-3)

        tmp_t["y_ov"] = np.log(n_open / tmp_t["close"])
        tmp_t["y_intra"] = np.log(n_close1 / n_open)
        tmp_t["y_h2"] = np.log(n_close2 / tmp_t["close"])
        tmp_t["y_h3"] = np.log(n_close3 / tmp_t["close"])
        tmp_t["v_h2"] = ((tmp_t["istrade"] == 1.0) & (n_tr2 == 1.0) & tmp_t["y_h2"].notna() & np.isfinite(tmp_t["y_h2"])).astype(np.float32)
        tmp_t["v_h3"] = ((tmp_t["istrade"] == 1.0) & (n_tr3 == 1.0) & tmp_t["y_h3"].notna() & np.isfinite(tmp_t["y_h3"])).astype(np.float32)
        tmp_t = tmp_t.sort_values(["date", "clean_ticker"]).reset_index(drop=True)

        y_ov_raw = tmp_t["y_ov"].fillna(0.0).to_numpy(dtype=np.float32).reshape(T, N)
        y_intra_raw = tmp_t["y_intra"].fillna(0.0).to_numpy(dtype=np.float32).reshape(T, N)
        y_h2_raw = tmp_t["y_h2"].fillna(0.0).to_numpy(dtype=np.float32).reshape(T, N)
        y_h3_raw = tmp_t["y_h3"].fillna(0.0).to_numpy(dtype=np.float32).reshape(T, N)
        m_h2 = tmp_t["v_h2"].to_numpy(dtype=np.float32).reshape(T, N)
        m_h3 = tmp_t["v_h3"].to_numpy(dtype=np.float32).reshape(T, N)

        y_rank_gauss = _cs_rank_gauss_2d(y_raw, valid_mat)
        y_ov_rg = _cs_rank_gauss_2d(y_ov_raw, valid_mat)
        y_intra_rg = _cs_rank_gauss_2d(y_intra_raw, valid_mat)
        y_h2_rg = _cs_rank_gauss_2d(y_h2_raw, m_h2)
        y_h3_rg = _cs_rank_gauss_2d(y_h3_raw, m_h3)

        split_indices = {s: [] for s in SPLIT_NAMES}
        for t in range(LOOKBACK_DAYS - 1, T):
            if valid_mat[t].sum() >= 10:
                split_indices[str(split_per_day[t])].append(t)

        # Build TRUE un-zscored daily market regime tensors [T, M], scaled strictly on Train days!
        train_day_mask = split_per_day == "train"
        df_day = self.df
        grp_d = df_day.groupby("date", sort=True)
        mkt_price_cols = [
            grp_d["ret_1d"].mean(),
            grp_d["intraday_ret"].mean(),
            grp_d["overnight_ret"].mean(),
            grp_d["hl_range"].mean(),
            grp_d["close_to_vwap"].mean(),
            grp_d["log_vol"].mean(),
            grp_d["log_amount"].mean(),
            grp_d["ret_1d"].std(),
            grp_d["intraday_ret"].std(),
            grp_d["hl_range"].std(),
            grp_d["close_to_vwap"].std(),
            grp_d["log_vol"].std(),
            grp_d["ret_1d"].apply(lambda s: (s > 0).mean()),
            grp_d["limit_up_flag"].mean(),
            grp_d["limit_down_flag"].mean(),
        ]
        M_price_raw = np.column_stack([s.to_numpy(dtype=np.float32) for s in mkt_price_cols])
        M_price_raw = np.nan_to_num(M_price_raw, nan=0.0, posinf=0.0, neginf=0.0)
        mp_mean = M_price_raw[train_day_mask].mean(axis=0, keepdims=True)
        mp_std = M_price_raw[train_day_mask].std(axis=0, keepdims=True)
        M_price = np.clip((M_price_raw - mp_mean) / (mp_std + 1e-6), -5.0, 5.0).astype(np.float32)

        mkt_news_cols = [
            np.log1p(grp_d["news_cnt"].sum()),
            grp_d["news_wsent_mean"].mean(),
            grp_d["news_wsent_mean"].std(),
            grp_d["news_neg_ratio"].mean(),
        ]
        if "news_highrel_cnt_log" in df_day.columns:
            mkt_news_cols.append(grp_d["news_highrel_cnt_log"].mean())
        if "news_event_alpha_deid" in df_day.columns:
            mkt_news_cols.append(grp_d["news_event_alpha_deid"].mean())
        if "bge_novelty" in df_day.columns:
            mkt_news_cols.append(grp_d["bge_novelty"].mean())
        if "bge_alpha_innov" in df_day.columns:
            mkt_news_cols.append(grp_d["bge_alpha_innov"].mean())
        M_news_raw = np.column_stack([s.to_numpy(dtype=np.float32) for s in mkt_news_cols])
        M_news_raw = np.nan_to_num(M_news_raw, nan=0.0, posinf=0.0, neginf=0.0)
        mn_mean = M_news_raw[train_day_mask].mean(axis=0, keepdims=True)
        mn_std = M_news_raw[train_day_mask].std(axis=0, keepdims=True)
        M_news = np.clip((M_news_raw - mn_mean) / (mn_std + 1e-6), -5.0, 5.0).astype(np.float32)

        M_price_news = np.concatenate([M_price, M_news], axis=1)

        payload = {
            "X_norm": X_norm,
            "M_price": M_price,
            "M_price_news": M_price_news,
            "y_raw": y_raw,
            "y_rank_gauss": y_rank_gauss,
            "y_ov_raw": y_ov_raw,
            "y_ov_rg": y_ov_rg,
            "y_intra_raw": y_intra_raw,
            "y_intra_rg": y_intra_rg,
            "y_h2_rg": y_h2_rg,
            "m_h2": m_h2,
            "y_h3_rg": y_h3_rg,
            "m_h3": m_h3,
            "valid_mat": valid_mat,
            "split_indices": split_indices,
            "n_features": F,
            "seq_cols": seq_cols,
            "T": T,
            "N": N,
        }
        self._tensor_cache[cache_key] = payload
        return payload

    def get_retrieval_signals(self) -> DualRetrievalSignals:
        if self._retrieval_cache is None:
            print("[DataCache] Computing strictly Train-only Peer-Graph & Historical Event Analog Retrieval...", flush=True)
            train_mask = ((self.df["split"] == "train") & self.df["is_valid_target"]).to_numpy()
            self._retrieval_cache = compute_dual_retrieval_signals(
                self.df,
                fit_row_mask=train_mask,
                target_col="target_log_ret",
            )
        return self._retrieval_cache


def _audit_predictions(df: pd.DataFrame, pred: np.ndarray) -> None:
    if len(pred) != len(df):
        raise AssertionError(f"Prediction length mismatch: {len(pred)} vs {len(df)}")
    valid_mask = df["is_valid_target"].to_numpy()
    pv = pred[valid_mask]
    if not np.all(np.isfinite(pv)):
        raise AssertionError("Non-finite predictions detected on valid target rows!")
    if float(np.std(pv)) < 1e-12:
        raise AssertionError("Degenerate constant predictions detected!")


def _save_split_predictions(df: pd.DataFrame, pred: np.ndarray, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = df[["date", "clean_ticker", "split", "is_valid_target", "target_log_ret"]].copy()
    base["pred"] = pred.astype(np.float64)
    # Save all scores independently of next-day labels. preds_* is evaluation-only.
    base[["date","clean_ticker","pred"]].to_parquet(out_dir / "scores_full.parquet",index=False)
    for split in SPLIT_NAMES:
        sub = base[(base["split"] == split) & base["is_valid_target"]].drop(columns=["split", "is_valid_target"])
        sub.to_parquet(out_dir / f"preds_{split}.parquet", index=False)


def load_full_scores(df: pd.DataFrame, directory: Path) -> np.ndarray:
    scores = pd.read_parquet(directory / "scores_full.parquet")
    keys = ["date", "clean_ticker"]
    aligned = df[keys].merge(scores, on=keys, how="left", validate="1:1", sort=False)
    if not np.isfinite(aligned["pred"]).all():
        raise ValueError(f"Incomplete cross-section in {directory}. Regenerate full predictions.")
    return aligned["pred"].to_numpy(dtype=np.float64)


def _compute_train_time_weights(df: pd.DataFrame, train_mask: np.ndarray, halflife: float) -> Optional[np.ndarray]:
    """Exponential time-decay sample weights for Train rows (recent days weighted higher)."""
    if halflife <= 0:
        return None
    train_dates = df.loc[train_mask, "date"]
    uniq = sorted(train_dates.unique())
    rank_map = {d: i for i, d in enumerate(uniq)}
    age = np.array([(len(uniq) - 1) - rank_map[d] for d in train_dates], dtype=np.float64)
    w = np.power(0.5, age / float(halflife))
    return w / np.mean(w)


def _run_ridge(spec: ExperimentSpec, cache: SharedDatasetCache) -> Tuple[np.ndarray, float]:
    df = cache.df
    feat_cols = cache.get_tabular_features(spec.feature_set)
    train_mask = ((df["split"] == "train") & df["is_valid_target"]).to_numpy()

    X_all = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    scaler = StandardScaler()
    scaler.fit(X_all[train_mask])
    X_scaled = np.clip(scaler.transform(X_all), -5.0, 5.0)

    y_target = make_target_series(df, spec.target_mode).to_numpy(dtype=np.float64)
    alpha = float(spec.params.get("alpha", 5000.0))
    halflife = float(spec.params.get("time_decay_halflife", 0.0))
    sw = _compute_train_time_weights(df, train_mask, halflife)

    model = Ridge(alpha=alpha, random_state=spec.seeds[0])
    model.fit(X_scaled[train_mask], y_target[train_mask], sample_weight=sw)
    preds = model.predict(X_scaled)

    if spec.target_mode != "raw":
        a, b = fit_affine_calibration(preds[train_mask], df.loc[train_mask, "target_log_ret"].to_numpy())
        preds = a * preds + b

    # Ridge is deterministic across seeds
    return preds, 0.0


def _run_lgbm(spec: ExperimentSpec, cache: SharedDatasetCache) -> Tuple[np.ndarray, float]:
    df = cache.df
    feat_cols = cache.get_tabular_features(spec.feature_set)
    train_mask = ((df["split"] == "train") & df["is_valid_target"]).to_numpy()
    val_mask = ((df["split"] == "val") & df["is_valid_target"]).to_numpy()

    X_all = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_target = make_target_series(df, spec.target_mode).to_numpy(dtype=np.float64)
    y_raw_train = df.loc[train_mask, "target_log_ret"].to_numpy(dtype=np.float64)
    halflife = float(spec.params.get("time_decay_halflife", 0.0))
    sw = _compute_train_time_weights(df, train_mask, halflife)

    seed_preds = []
    seed_val_ics = []

    for seed in spec.seeds:
        lgb_params = dict(
            n_estimators=int(spec.params.get("n_estimators", 1000)),
            learning_rate=float(spec.params.get("learning_rate", 0.02)),
            num_leaves=int(spec.params.get("num_leaves", 15)),
            max_depth=int(spec.params.get("max_depth", 4)),
            min_child_samples=int(spec.params.get("min_child_samples", 200)),
            subsample=float(spec.params.get("subsample", 0.7)),
            subsample_freq=1,
            colsample_bytree=float(spec.params.get("colsample_bytree", 0.7)),
            reg_alpha=float(spec.params.get("reg_alpha", 5.0)),
            reg_lambda=float(spec.params.get("reg_lambda", 20.0)),
            objective=str(spec.params.get("objective", "regression")),
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        model = lgb.LGBMRegressor(**lgb_params)
        model.fit(
            X_all.loc[train_mask],
            y_target[train_mask],
            sample_weight=sw,
            eval_set=[(X_all.loc[val_mask], y_target[val_mask])],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        p = model.predict(X_all)
        if spec.target_mode != "raw":
            a, b = fit_affine_calibration(p[train_mask], y_raw_train)
            p = a * p + b
        seed_preds.append(p)

        val_df = pd.DataFrame(
            {"date": df.loc[val_mask, "date"], "pred": p[val_mask], "target": df.loc[val_mask, "target_log_ret"]}
        )
        vm, _ = compute_daily_metrics(val_df)
        seed_val_ics.append(vm["mean_rank_ic"])

    avg_pred = np.mean(seed_preds, axis=0)
    seed_std = float(np.std(seed_val_ics, ddof=1)) if len(seed_val_ics) > 1 else 0.0
    return avg_pred, seed_std


def _gather_nn_batch(
    td: Dict[str, object],
    day_indices: List[int],
    device: torch.device,
    market_key: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    X_norm: np.ndarray = td["X_norm"]
    y_raw: np.ndarray = td["y_raw"]
    valid_mat: np.ndarray = td["valid_mat"]
    L = LOOKBACK_DAYS

    x_list = [X_norm[t - L + 1 : t + 1].transpose(1, 0, 2) for t in day_indices]
    x = torch.from_numpy(np.stack(x_list, axis=0)).to(device)
    y = torch.from_numpy(y_raw[day_indices]).to(device)
    m = torch.from_numpy(valid_mat[day_indices]).to(device)
    mkt = None
    if market_key is not None:
        M_arr: np.ndarray = td[market_key]
        m_list = [M_arr[t - L + 1 : t + 1] for t in day_indices]
        mkt = torch.from_numpy(np.stack(m_list, axis=0)).to(device)  # [B, L, M]
    return x, y, m, mkt


@torch.no_grad()
def _predict_nn_full(
    model: torch.nn.Module,
    td: Dict[str, object],
    device: torch.device,
    batch_days: int = 32,
    market_key: Optional[str] = None,
) -> np.ndarray:
    model.eval()
    T, N = td["T"], td["N"]
    out_mat = np.zeros((T, N), dtype=np.float64)
    all_days = list(range(LOOKBACK_DAYS - 1, T))
    for i in range(0, len(all_days), batch_days):
        b_idx = all_days[i : i + batch_days]
        x, _, _, mkt = _gather_nn_batch(td, b_idx, device, market_key=market_key)
        preds = (model(x, mkt) if mkt is not None else model(x)).cpu().numpy()
        out_mat[b_idx] = preds
    return out_mat.reshape(-1)


def _run_nn(spec: ExperimentSpec, cache: SharedDatasetCache) -> Tuple[np.ndarray, float]:
    df = cache.df
    input_norm = str(spec.params.get("input_norm", "zscore"))
    td = cache.get_sequence_tensor(spec.feature_set, input_norm=input_norm)
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

    arch = str(spec.params.get("arch", "gru_csattn"))
    loss_type = str(spec.params.get("loss", "ic_mse"))
    epochs = int(spec.params.get("epochs", 25))
    batch_days = int(spec.params.get("batch_days", 32))
    lr = float(spec.params.get("lr", 1.2e-3))
    weight_decay = float(spec.params.get("weight_decay", 1e-3))
    patience = int(spec.params.get("patience", 7))
    mse_weight = float(spec.params.get("mse_weight", 50.0))
    halflife = float(spec.params.get("time_decay_halflife", 0.0))
    w_ov = float(spec.params.get("w_ov", 0.35))
    w_intra = float(spec.params.get("w_intra", 0.35))
    w_aux_h = float(spec.params.get("w_aux_h", 0.15))

    market_key: Optional[str] = None
    build_params = dict(spec.params)
    if arch == "true_mktgate_transformer":
        regime_mode = str(spec.params.get("market_regime", "price"))
        market_key = "M_price_news" if regime_mode == "price_news" else "M_price"
        build_params["market_dim"] = int(td[market_key].shape[1])

    train_mask = ((df["split"] == "train") & df["is_valid_target"]).to_numpy()
    val_mask = ((df["split"] == "val") & df["is_valid_target"]).to_numpy()
    y_raw_train = df.loc[train_mask, "target_log_ret"].to_numpy(dtype=np.float64)

    train_days_base = list(td["split_indices"]["train"])
    max_train_day = max(train_days_base)

    seed_preds = []
    seed_val_ics = []

    for seed in spec.seeds:
        set_all_seeds(seed)
        model = build_nn_model(arch, td["n_features"], LOOKBACK_DAYS, build_params).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        train_days = list(train_days_base)
        best_score = -1e9
        best_state = None
        bad_epochs = 0

        for _ in range(epochs):
            model.train()
            random.shuffle(train_days)
            for i in range(0, len(train_days), batch_days):
                b_idx = train_days[i : i + batch_days]
                x, y, m, mkt = _gather_nn_batch(td, b_idx, device, market_key=market_key)
                opt.zero_grad()

                if arch == "decomposed_dualtf":
                    comp = model(x, return_components=True)
                    y_rg = torch.from_numpy(td["y_rank_gauss"][b_idx]).to(device)
                    y_ov_raw = torch.from_numpy(td["y_ov_raw"][b_idx]).to(device)
                    y_ov_rg = torch.from_numpy(td["y_ov_rg"][b_idx]).to(device)
                    y_in_raw = torch.from_numpy(td["y_intra_raw"][b_idx]).to(device)
                    y_in_rg = torch.from_numpy(td["y_intra_rg"][b_idx]).to(device)

                    use_rank = (loss_type == "rank_ic_mse")
                    tgt_tot = y_rg if use_rank else y
                    tgt_ov = y_ov_rg if use_rank else y_ov_raw
                    tgt_in = y_in_rg if use_rank else y_in_raw

                    loss_tot = cross_sectional_ic_loss(comp["total"], tgt_tot, m) + mse_weight * masked_mse_loss(comp["total"], y, m)
                    loss_ov = cross_sectional_ic_loss(comp["ov"], tgt_ov, m) + mse_weight * masked_mse_loss(comp["ov"], y_ov_raw, m)
                    loss_in = cross_sectional_ic_loss(comp["intra"], tgt_in, m) + mse_weight * masked_mse_loss(comp["intra"], y_in_raw, m)
                    loss = loss_tot + w_ov * loss_ov + w_intra * loss_in

                    if "h2" in comp and "h3" in comp:
                        y_h2_rg = torch.from_numpy(td["y_h2_rg"][b_idx]).to(device)
                        m_h2 = torch.from_numpy(td["m_h2"][b_idx]).to(device)
                        y_h3_rg = torch.from_numpy(td["y_h3_rg"][b_idx]).to(device)
                        m_h3 = torch.from_numpy(td["m_h3"][b_idx]).to(device)
                        loss = loss + w_aux_h * (
                            cross_sectional_ic_loss(comp["h2"], y_h2_rg, m_h2)
                            + cross_sectional_ic_loss(comp["h3"], y_h3_rg, m_h3)
                        )
                else:
                    pred = model(x, mkt) if mkt is not None else model(x)
                    if halflife > 0 and loss_type == "ic_mse":
                        age = torch.tensor([max_train_day - d for d in b_idx], dtype=torch.float32, device=device)
                        dw = torch.pow(0.5, age / halflife)
                        dw = dw / (dw.mean() + 1e-8)

                        cnt = m.sum(dim=1, keepdim=True).clamp(min=1.0)
                        pm = (pred * m).sum(dim=1, keepdim=True) / cnt
                        tm = (y * m).sum(dim=1, keepdim=True) / cnt
                        pc, tc = (pred - pm) * m, (y - tm) * m
                        ic_per_day = (pc * tc).sum(dim=1) / (
                            torch.sqrt((pc ** 2).sum(dim=1) + 1e-8) * torch.sqrt((tc ** 2).sum(dim=1) + 1e-8) + 1e-8
                        )
                        mse_per_day = ((pred - y) ** 2 * m).sum(dim=1) / (m.sum(dim=1) + 1e-8)
                        loss = (-ic_per_day * dw).mean() + mse_weight * (mse_per_day * dw).mean()
                    elif loss_type == "rank_ic_mse":
                        y_rg = torch.from_numpy(td["y_rank_gauss"][b_idx]).to(device)
                        loss = cross_sectional_ic_loss(pred, y_rg, m) + mse_weight * masked_mse_loss(pred, y, m)
                    elif loss_type == "mse":
                        loss = masked_mse_loss(pred, y, m)
                    elif loss_type == "pairwise":
                        loss = pairwise_ranking_loss(pred, y, m, temp=float(spec.params.get("temp", 1.0)))
                    elif loss_type == "ic":
                        loss = cross_sectional_ic_loss(pred, y, m)
                    elif loss_type == "ic_mse":
                        loss = combined_ic_mse_loss(pred, y, m, mse_weight=mse_weight)
                    elif loss_type == "listnet":
                        loss = listnet_loss(pred, y, m)
                    elif loss_type == "ic_rank_mse":
                        loss = combined_ic_rank_mse_loss(
                            pred, y, m, mse_weight=mse_weight, rank_weight=float(spec.params.get("rank_weight", 0.25))
                        )
                    else:
                        raise ValueError(f"Unknown NN loss: {loss_type}")

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            # Evaluate strictly on Val
            p_full = np.zeros(len(df))
            model.eval()
            days = td["split_indices"]["val"]
            with torch.no_grad():
                for j in range(0,len(days),batch_days):
                    idx = days[j:j+batch_days]
                    x, _, _, mkt = _gather_nn_batch(td, idx, device, market_key=market_key)
                    p_full.reshape(td["T"], td["N"])[idx] = (model(x,mkt) if mkt is not None else model(x)).cpu().numpy()
            val_df = pd.DataFrame(
                {"date": df.loc[val_mask, "date"], "pred": p_full[val_mask], "target": df.loc[val_mask, "target_log_ret"]}
            )
            vm, _ = compute_daily_metrics(val_df)
            score = -vm["mse"] if loss_type == "mse" else vm["mean_rank_ic"]
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        p_full = _predict_nn_full(model, td, device, batch_days=batch_days, market_key=market_key)
        # Affine calibration strictly on Train so MSE is always well-calibrated
        a, b = fit_affine_calibration(p_full[train_mask], y_raw_train)
        p_cal = a * p_full + b
        seed_preds.append(p_cal)

        val_df = pd.DataFrame(
            {"date": df.loc[val_mask, "date"], "pred": p_cal[val_mask], "target": df.loc[val_mask, "target_log_ret"]}
        )
        vm, _ = compute_daily_metrics(val_df)
        seed_val_ics.append(vm["mean_rank_ic"])

    # Cross-sectionally average calibrated predictions across seeds
    avg_pred = np.mean(seed_preds, axis=0)
    seed_std = float(np.std(seed_val_ics, ddof=1)) if len(seed_val_ics) > 1 else 0.0
    return avg_pred, seed_std


def _cs_zscore_series(dates: pd.Series, values: np.ndarray) -> np.ndarray:
    s = pd.Series(values)
    grp = s.groupby(dates.to_numpy(), sort=False)
    mean = grp.transform("mean").to_numpy()
    std = grp.transform("std").replace(0.0, np.nan).to_numpy()
    return np.nan_to_num((values - mean) / (std + 1e-8), nan=0.0)


def _run_ensemble(
    spec: ExperimentSpec,
    cache: SharedDatasetCache,
    registry: ExperimentRegistry,
) -> Tuple[np.ndarray, float]:
    """Blend saved predictions of diverse models using Val-only weight selection (zero Test peek)."""
    member_ids: List[str] = list(spec.params.get("members", []))
    if not member_ids:
        # Auto-select top-K diverse models from registry by Val selection score
        k = int(spec.params.get("top_k", 3))
        rows = [r for r in registry.load_all() if r.get("status") in ("PROMOTED", "KEPT") and r.get("family") != "ensemble"]
        rows = sorted(rows, key=lambda r: r["selection_score"], reverse=True)
        # Pick best from each family first for genuine diversity, then fill remaining
        seen_families = set()
        picked = []
        for r in rows:
            if r["family"] not in seen_families:
                picked.append(r["exp_id"])
                seen_families.add(r["family"])
        for r in rows:
            if len(picked) >= k:
                break
            if r["exp_id"] not in picked:
                picked.append(r["exp_id"])
        member_ids = picked[:k]

    if len(member_ids) < 2:
        raise ValueError(f"Ensemble needs at least 2 members, got: {member_ids}")

    df = cache.df
    key_cols = ["date", "clean_ticker"]

    # Load each member's saved train/val/test predictions and map back onto cache.df index
    member_arrays = []
    for mid in member_ids:
        mdir = registry.preds_root / mid
        aligned = load_full_scores(df, mdir)
        # Cross-sectionally standardize each member per day so scales match before blending
        aligned_z = _cs_zscore_series(df["date"], aligned)
        member_arrays.append(aligned_z)

    M = np.stack(member_arrays, axis=1)  # [N_rows, K]
    K = len(member_ids)
    mode = str(spec.params.get("blend_mode", "val_opt"))  # "equal" or "val_opt"

    val_mask = ((df["split"] == "val") & df["is_valid_target"]).to_numpy()
    train_mask = ((df["split"] == "train") & df["is_valid_target"]).to_numpy()

    if mode == "equal":
        weights = np.ones(K, dtype=np.float64) / K
    else:
        # Optimize simplex weights strictly on Val Mean Rank-IC (with L2 shrinkage toward equal weights)
        val_dates = df.loc[val_mask, "date"].reset_index(drop=True)
        val_y = df.loc[val_mask, "target_log_ret"].to_numpy(dtype=np.float64)
        M_val = M[val_mask]
        reg = float(spec.params.get("weight_l2", 0.01))

        def neg_val_ic(raw_w: np.ndarray) -> float:
            w = np.exp(raw_w - np.max(raw_w))
            w = w / np.sum(w)
            blend = M_val @ w
            vdf = pd.DataFrame({"date": val_dates, "pred": blend, "target": val_y})
            vm, _ = compute_daily_metrics(vdf)
            penalty = reg * float(np.sum((w - 1.0 / K) ** 2))
            return -vm["mean_rank_ic"] + penalty

        res = minimize(neg_val_ic, np.zeros(K), method="Nelder-Mead", options={"maxiter": 200})
        w_opt = np.exp(res.x - np.max(res.x))
        weights = w_opt / np.sum(w_opt)

    spec.params["resolved_members"] = member_ids
    spec.params["resolved_weights"] = [round(float(w), 4) for w in weights]
    print(f"  [Ensemble] Members={member_ids} | Weights={spec.params['resolved_weights']}", flush=True)

    blended = M @ weights
    a, b = fit_affine_calibration(blended[train_mask], df.loc[train_mask, "target_log_ret"].to_numpy())
    blended_cal = a * blended + b
    return blended_cal, 0.0


def _run_retrieval(
    spec: ExperimentSpec,
    cache: SharedDatasetCache,
    registry: ExperimentRegistry,
) -> Tuple[np.ndarray, float]:
    """Augment a saved base model with strictly Train-only Peer-Stock & Historical Event Retrieval."""
    base_id = str(spec.params["base_exp_id"])
    bdir = registry.preds_root / base_id
    if not bdir.exists():
        raise FileNotFoundError(f"Base model predictions not found: {bdir}")

    df = cache.df
    key_cols = ["date", "clean_ticker"]
    base_pred = load_full_scores(df, bdir)
    signals = cache.get_retrieval_signals()
    train_mask = ((df["split"] == "train") & df["is_valid_target"]).to_numpy()
    y_raw = df["target_log_ret"].fillna(0.0).to_numpy(dtype=np.float64)

    preds = calibrate_and_fuse_retrieval(
        base_pred=base_pred,
        signals=signals,
        dates_arr=df["date"].to_numpy(),
        fit_row_mask=train_mask,
        y_target_raw=y_raw,
        T=len(cache.dates),
        N=len(cache.tickers),
        use_peer=bool(spec.params.get("use_peer", True)),
        use_event=bool(spec.params.get("use_event", True)),
        use_vol_risk=bool(spec.params.get("use_vol_risk", True)),
        peer_spec_weight=float(spec.params.get("peer_spec_weight", 0.09)),
        peer_prop_weight=float(spec.params.get("peer_prop_weight", 0.05)),
        oos_base_shrink=float(spec.params.get("oos_base_shrink", 0.75)),
        oos_event_shrink=float(spec.params.get("oos_event_shrink", 0.85)),
    )
    return preds, 0.0


def run_experiment(
    spec: ExperimentSpec,
    cache: SharedDatasetCache,
    registry: ExperimentRegistry,
) -> ExperimentRecord:
    """Execute one experiment, audit predictions, judge on Val ONLY, save artifacts & log."""
    t0 = time.time()
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n>>> Running [{spec.exp_id}] ({spec.track} | {spec.family} | {spec.feature_set} | {spec.target_mode})", flush=True)
    print(f"    Hypothesis: {spec.hypothesis}", flush=True)

    try:
        if spec.family == "ridge":
            preds, seed_std = _run_ridge(spec, cache)
        elif spec.family == "lgbm":
            preds, seed_std = _run_lgbm(spec, cache)
        elif spec.family == "nn":
            preds, seed_std = _run_nn(spec, cache)
        elif spec.family == "ensemble":
            preds, seed_std = _run_ensemble(spec, cache, registry)
        elif spec.family == "retrieval":
            preds, seed_std = _run_retrieval(spec, cache, registry)
        else:
            raise ValueError(f"Unsupported model family: {spec.family}")

        _audit_predictions(cache.df, preds)

        # Save Train, Val, and Test predictions (Test metrics are NOT computed or displayed here!)
        pred_dir = registry.preds_root / spec.exp_id
        _save_split_predictions(cache.df, preds, pred_dir)
        (pred_dir / "spec.json").write_text(json.dumps(spec.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

        # Evaluate ONLY on Train & Val
        df = cache.df
        tr_mask = ((df["split"] == "train") & df["is_valid_target"]).to_numpy()
        va_mask = ((df["split"] == "val") & df["is_valid_target"]).to_numpy()

        tr_m, _ = compute_daily_metrics(
            pd.DataFrame({"date": df.loc[tr_mask, "date"], "pred": preds[tr_mask], "target": df.loc[tr_mask, "target_log_ret"]})
        )
        va_m, _ = compute_daily_metrics(
            pd.DataFrame({"date": df.loc[va_mask, "date"], "pred": preds[va_mask], "target": df.loc[va_mask, "target_log_ret"]})
        )

        status, reason, score = registry.judge_candidate(
            val_rank_ic=va_m["mean_rank_ic"],
            val_icir=va_m["rank_icir"],
            val_mse=va_m["mse"],
            family=spec.family,
        )
        elapsed = time.time() - t0
        record = ExperimentRecord(
            exp_id=spec.exp_id,
            timestamp=ts,
            track=spec.track,
            family=spec.family,
            feature_set=spec.feature_set,
            target_mode=spec.target_mode,
            hypothesis=spec.hypothesis,
            params=spec.params,
            seeds=spec.seeds,
            duration_sec=round(elapsed, 2),
            status=status,
            decision_reason=reason,
            train_rank_ic=tr_m["mean_rank_ic"],
            train_mse=tr_m["mse"],
            val_rank_ic=va_m["mean_rank_ic"],
            val_rank_ic_seed_std=seed_std,
            val_icir=va_m["rank_icir"],
            val_win_rate=va_m["rank_ic_win_rate"],
            val_mse=va_m["mse"],
            val_ls_bps=va_m["ls_daily_bps"],
            selection_score=score,
            pred_dir=str(pred_dir),
        )
        registry.append(record)
        print(
            f"<<< [{spec.exp_id}] {status} in {elapsed:.1f}s | "
            f"Val Rank-IC={va_m['mean_rank_ic']:+.4f} (±{seed_std:.4f}), ICIR={va_m['rank_icir']:+.3f}, "
            f"MSE={va_m['mse']:.3e}, L-S={va_m['ls_daily_bps']:+.1f}bps/d | [Test LOCKED]",
            flush=True,
        )
        return record

    except Exception as exc:
        elapsed = time.time() - t0
        tb = traceback.format_exc()
        print(f"!!! [{spec.exp_id}] FAILED in {elapsed:.1f}s: {exc}", flush=True)
        record = ExperimentRecord(
            exp_id=spec.exp_id,
            timestamp=ts,
            track=spec.track,
            family=spec.family,
            feature_set=spec.feature_set,
            target_mode=spec.target_mode,
            hypothesis=spec.hypothesis,
            params=spec.params,
            seeds=spec.seeds,
            duration_sec=round(elapsed, 2),
            status="FAILED",
            decision_reason="Execution error",
            error_msg=f"{exc}\n{tb[-400:]}",
        )
        registry.append(record)
        return record
