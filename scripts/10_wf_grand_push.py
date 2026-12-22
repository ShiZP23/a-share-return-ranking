"""Quarterly Ridge experts. Script 11 evaluates their equal-weight fusion with DualTF."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import OUTPUT_DIR
from src.features import FIN_PRIOR_DAILY_COLS
from src.metrics import compute_daily_metrics

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Import helpers from 05_walk_forward.py cleanly
_wf_spec = importlib.util.spec_from_file_location(
    "wf_mod", str(Path(__file__).resolve().parent / "05_walk_forward.py")
)
wf_mod = importlib.util.module_from_spec(_wf_spec)
_wf_spec.loader.exec_module(wf_mod)

WF_DIR = OUTPUT_DIR / "research" / "walk_forward"
PR_DIR = OUTPUT_DIR / "research" / "predictions"


def add_prior_tabular_features(df: pd.DataFrame, price_feats: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    df = df.sort_values(["clean_ticker", "date"]).reset_index(drop=True)
    g = df.groupby("clean_ticker", sort=False)
    extra = {}
    for c in FIN_PRIOR_DAILY_COLS:
        extra[f"{c}_m5"] = g[c].transform(lambda s: s.rolling(5, min_periods=1).mean()).astype(np.float32)
    df = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)

    cs_cols = list(FIN_PRIOR_DAILY_COLS) + [f"{c}_m5" for c in FIN_PRIOR_DAILY_COLS]
    gd = df.groupby("date", sort=False)
    cs_out = {}
    for c in cs_cols:
        m = gd[c].transform("mean")
        s = gd[c].transform("std").replace(0.0, np.nan)
        cs_out[f"{c}_csz"] = ((df[c] - m) / (s + 1e-8)).fillna(0.0).clip(-5.0, 5.0).astype(np.float32)
    df = pd.concat([df, pd.DataFrame(cs_out, index=df.index)], axis=1)
    df = df.sort_values(["date", "clean_ticker"]).reset_index(drop=True)

    # Also add continuous decomposed targets for causal expanding folds
    df_s = df.sort_values(["clean_ticker", "date"])
    gs = df_s.groupby("clean_ticker", sort=False)
    n_open = gs["open"].shift(-1)
    n_close = gs["close"].shift(-1)
    df_s["wf_y_ov"] = np.log(n_open / df_s["close"])
    df_s["wf_y_intra"] = np.log(n_close / n_open)
    df = df_s.sort_values(["date", "clean_ticker"]).reset_index(drop=True)

    full_feats = price_feats + cs_cols + list(cs_out.keys())
    return df, full_feats


def _cs_rank(df: pd.DataFrame, col: str) -> np.ndarray:
    g = df.groupby("date", sort=False)[col]
    return ((g.rank(pct=True) - 0.5) * 2.0).fillna(0.0).to_numpy(dtype=np.float64)


def _cs_z_arr(dates: pd.Series, vals: np.ndarray) -> np.ndarray:
    s = pd.Series(vals)
    g = s.groupby(dates.to_numpy(), sort=False)
    return np.nan_to_num(((vals - g.transform("mean").to_numpy()) / (g.transform("std").replace(0.0, np.nan).to_numpy() + 1e-8)), nan=0.0)


def run_wf_ridge_decomposed_and_priors(df: pd.DataFrame, feat_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X_all = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    y_tot_rank = _cs_rank(df, "wf_target_log_ret")
    y_ov_rank = _cs_rank(df, "wf_y_ov")
    y_in_rank = _cs_rank(df, "wf_y_intra")
    y_raw = df["wf_target_log_ret"].fillna(0.0).to_numpy(dtype=np.float64)

    alphas = [2000.0, 5000.0, 12000.0, 25000.0]
    parts_priors = []
    parts_decomp = []

    for fold in wf_mod.QUARTER_FOLDS:
        tr_m, va_m, te_m = wf_mod.make_fold_masks(df, fold)
        # Score all stocks first. Do not condition either expert on tomorrow's tradability.
        te_m = df.date.dt.strftime("%Y-%m-%d").between(fold["test_start"],fold["test_end"]).to_numpy()
        sc_tr = StandardScaler().fit(X_all[tr_m])
        Xs_tr = np.clip(sc_tr.transform(X_all), -5.0, 5.0)

        # 1. Select best alpha strictly on causal Val window
        best_a, best_ic = 5000.0, -1e9
        for a in alphas:
            m = Ridge(alpha=a, random_state=42).fit(Xs_tr[tr_m], y_tot_rank[tr_m])
            pv = m.predict(Xs_tr[va_m])
            vdf = pd.DataFrame({"date": df.loc[va_m, "date"], "pred": pv, "target": y_raw[va_m]})
            vm, _ = compute_daily_metrics(vdf)
            if vm["mean_rank_ic"] > best_ic:
                best_ic, best_a = vm["mean_rank_ic"], a

        # 2. Decomposed Overnight + Intraday specialists: pick optimal mix weight strictly on causal Val!
        m_ov_v = Ridge(alpha=best_a, random_state=42).fit(Xs_tr[tr_m], y_ov_rank[tr_m])
        m_in_v = Ridge(alpha=best_a, random_state=42).fit(Xs_tr[tr_m], y_in_rank[tr_m])
        pv_ov = _cs_z_arr(df["date"], m_ov_v.predict(Xs_tr))[va_m]
        pv_in = _cs_z_arr(df["date"], m_in_v.predict(Xs_tr))[va_m]
        best_w, best_dic = 0.5, -1e9
        for w_ov in (0.2, 0.35, 0.5, 0.65, 0.8):
            blend_v = w_ov * pv_ov + (1.0 - w_ov) * pv_in
            vdf = pd.DataFrame({"date": df.loc[va_m, "date"], "pred": blend_v, "target": y_raw[va_m]})
            vm, _ = compute_daily_metrics(vdf)
            if vm["mean_rank_ic"] > best_dic:
                best_dic, best_w = vm["mean_rank_ic"], w_ov

        print(f"  [{fold['name']}] Causal-Val selected alpha={best_a:.0f} (Val IC={best_ic:+.4f}) | Decomp w_ov={best_w:.2f} (Val IC={best_dic:+.4f})", flush=True)

        # Refit strictly on (Train + Val) before Test quarter!
        fit_m = tr_m | va_m
        sc_f = StandardScaler().fit(X_all[fit_m])
        Xs_f = np.clip(sc_f.transform(X_all), -5.0, 5.0)

        m_tot = Ridge(alpha=best_a, random_state=42).fit(Xs_f[fit_m], y_tot_rank[fit_m])
        p_fit = m_tot.predict(Xs_f[fit_m])
        p_te = m_tot.predict(Xs_f[te_m])
        ca, cb = wf_mod.fit_affine_calibration(p_fit, y_raw[fit_m])
        sub1 = df.loc[te_m, ["date", "clean_ticker", "target_log_ret"]].copy()
        sub1["pred"] = ca * p_te + cb
        parts_priors.append(sub1)

        m_ov = Ridge(alpha=best_a, random_state=42).fit(Xs_f[fit_m], y_ov_rank[fit_m])
        m_in = Ridge(alpha=best_a, random_state=42).fit(Xs_f[fit_m], y_in_rank[fit_m])
        pf_ov = _cs_z_arr(df["date"], m_ov.predict(Xs_f))[fit_m]
        pf_in = _cs_z_arr(df["date"], m_in.predict(Xs_f))[fit_m]
        pt_ov = _cs_z_arr(df.loc[te_m, "date"], m_ov.predict(Xs_f[te_m]))
        pt_in = _cs_z_arr(df.loc[te_m, "date"], m_in.predict(Xs_f[te_m]))
        pf_dec = best_w * pf_ov + (1.0 - best_w) * pf_in
        pt_dec = best_w * pt_ov + (1.0 - best_w) * pt_in
        da, db = wf_mod.fit_affine_calibration(pf_dec, y_raw[fit_m])
        sub2 = df.loc[te_m, ["date", "clean_ticker", "target_log_ret"]].copy()
        sub2["pred"] = da * pt_dec + db
        parts_decomp.append(sub2)

    return pd.concat(parts_priors, ignore_index=True), pd.concat(parts_decomp, ignore_index=True)


def main():
    df, cols = wf_mod.build_continuous_panel()
    df, cols = add_prior_tabular_features(df, cols)
    _, ridge = run_wf_ridge_decomposed_and_priors(df, cols)
    dest = OUTPUT_DIR / "revised"
    dest.mkdir(parents=True,exist_ok=True)
    ridge[["date","clean_ticker","pred"]].to_parquet(dest / "ridge_full.parquet",index=False)


if __name__ == "__main__":
    main()
