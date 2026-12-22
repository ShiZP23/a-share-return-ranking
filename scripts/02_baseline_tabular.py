"""Step 2: Leak-free Tabular Baselines (Zero, Ridge, LightGBM) with Price vs Price+News ablation."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import RANDOM_SEED, RESULTS_DIR, SPLIT_NAMES
from src.data import load_prices
from src.features import build_feature_panel
from src.metrics import compute_daily_metrics, format_metrics_line

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def fit_affine_calibration(pred_train: np.ndarray, y_train: np.ndarray) -> Tuple[float, float]:
    """Fit y ~ a * pred + b strictly on train to align ranking scores to log-return scale for MSE."""
    p = pred_train.astype(np.float64)
    y = y_train.astype(np.float64)
    var = np.var(p)
    if var < 1e-12:
        return 0.0, float(np.mean(y))
    a = float(np.cov(p, y, ddof=0)[0, 1] / var)
    b = float(np.mean(y) - a * np.mean(p))
    return a, b


def add_cs_target_zscore(df: pd.DataFrame) -> pd.Series:
    """Cross-sectional rank-normalised / z-scored target per day (computed only as training label)."""
    grp = df.groupby("date", sort=False)["target_log_ret"]
    mean = grp.transform("mean")
    std = grp.transform("std").replace(0.0, np.nan)
    return ((df["target_log_ret"] - mean) / (std + 1e-8)).clip(-4.0, 4.0).fillna(0.0)


def evaluate_predictions(
    df: pd.DataFrame,
    preds_all: np.ndarray,
    model_name: str,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, pd.DataFrame]]:
    tmp = df[["date", "split", "is_valid_target", "target_log_ret"]].copy()
    tmp["pred"] = preds_all
    summaries: Dict[str, Dict[str, float]] = {}
    dailies: Dict[str, pd.DataFrame] = {}
    for split in SPLIT_NAMES:
        sub = tmp[(tmp["split"] == split) & tmp["is_valid_target"]]
        m, daily = compute_daily_metrics(sub, pred_col="pred", target_col="target_log_ret")
        summaries[split] = m
        dailies[split] = daily
        print(format_metrics_line(model_name, split, m))
    return summaries, dailies


def run_ridge(
    df: pd.DataFrame,
    feat_cols: List[str],
    target_col: str,
    calibrate: bool = False,
    alpha: float = 1000.0,
) -> np.ndarray:
    train_mask = (df["split"] == "train") & df["is_valid_target"]
    X_all = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)

    scaler = StandardScaler()
    scaler.fit(X_all[train_mask])
    X_scaled = np.clip(scaler.transform(X_all), -5.0, 5.0)

    y_train = df.loc[train_mask, target_col].to_numpy(dtype=np.float64)
    model = Ridge(alpha=alpha, random_state=RANDOM_SEED)
    model.fit(X_scaled[train_mask], y_train)

    preds = model.predict(X_scaled)
    if calibrate:
        a, b = fit_affine_calibration(preds[train_mask], df.loc[train_mask, "target_log_ret"].to_numpy())
        preds = a * preds + b
    return preds


def run_lgbm(
    df: pd.DataFrame,
    feat_cols: List[str],
    target_col: str,
    calibrate: bool = False,
) -> Tuple[np.ndarray, pd.Series]:
    train_mask = (df["split"] == "train") & df["is_valid_target"]
    val_mask = (df["split"] == "val") & df["is_valid_target"]

    X_all = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_train = df.loc[train_mask, target_col].to_numpy(dtype=np.float64)
    y_val = df.loc[val_mask, target_col].to_numpy(dtype=np.float64)

    model = lgb.LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.02,
        num_leaves=15,
        max_depth=4,
        min_child_samples=200,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=5.0,
        reg_lambda=20.0,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_all.loc[train_mask],
        y_train,
        eval_set=[(X_all.loc[val_mask], y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    preds = model.predict(X_all)
    if calibrate:
        a, b = fit_affine_calibration(preds[train_mask], df.loc[train_mask, "target_log_ret"].to_numpy())
        preds = a * preds + b

    imp = pd.Series(model.booster_.feature_importance(importance_type="gain"), index=feat_cols).sort_values(ascending=False)
    return preds, imp


def plot_daily_ic_panels(
    dailies: Dict[str, pd.DataFrame],
    model_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharey=True)
    colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}

    for ax, split in zip(axes, SPLIT_NAMES):
        d = dailies[split].copy()
        d["roll20"] = d["rank_ic"].rolling(20, min_periods=5).mean()
        mean_ic = d["rank_ic"].mean()
        ax.plot(d["date"], d["rank_ic"], alpha=0.28, linewidth=0.8, color=colors[split], label="Daily Rank-IC")
        ax.plot(d["date"], d["roll20"], linewidth=1.8, color=colors[split], label="20d Rolling Mean")
        ax.axhline(mean_ic, linestyle="--", linewidth=1.2, color=colors[split], label=f"Split Mean = {mean_ic:+.4f}")
        ax.axhline(0.0, color="black", linewidth=0.7, alpha=0.6)
        ax.set_title(f"{model_name} | {split.upper()} | Mean Rank-IC = {mean_ic:+.4f} ({len(d)} days)")
        ax.set_ylabel("Daily Rank-IC")
        ax.legend(loc="upper right", fontsize=8, ncol=3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading prices & building <=15-day causal feature panel...")
    prices = load_prices()
    df, price_feats, news_feats = build_feature_panel(prices, use_news_cache=True)
    all_feats = price_feats + news_feats
    df["target_csz"] = add_cs_target_zscore(df)

    # Strict 15-day warm-up check: drop the very first 14 dates of train (global dates 0..13)
    # so every evaluated sample has a full 15-day history (val/test causally look back into prior split tail).
    all_dates = sorted(df["date"].unique())
    warmup_cutoff = all_dates[14]
    df.loc[df["date"] < warmup_cutoff, "is_valid_target"] = False

    print(f"Price features: {len(price_feats)}, News features: {len(news_feats)}, Total: {len(all_feats)}")
    print("=" * 110)

    all_results: Dict[str, Dict[str, Dict[str, float]]] = {}

    # 1. Zero baseline
    preds_zero = np.zeros(len(df), dtype=np.float64)
    all_results["Zero_Baseline"], _ = evaluate_predictions(df, preds_zero, "Zero_Baseline")
    print("-" * 110)

    # 2. Ridge (Price only) vs Ridge (Price + News) on CS-zscore target (calibrated for MSE)
    preds_ridge_p = run_ridge(df, price_feats, target_col="target_csz", calibrate=True, alpha=5000.0)
    all_results["Ridge_CSZ_Price"], _ = evaluate_predictions(df, preds_ridge_p, "Ridge_CSZ_Price")

    preds_ridge_pn = run_ridge(df, all_feats, target_col="target_csz", calibrate=True, alpha=5000.0)
    all_results["Ridge_CSZ_PriceNews"], _ = evaluate_predictions(df, preds_ridge_pn, "Ridge_CSZ_PriceNews")
    print("-" * 110)

    # 3. LightGBM on Raw Return (MSE) — Price vs Price+News
    preds_lgb_mse_p, _ = run_lgbm(df, price_feats, target_col="target_log_ret", calibrate=False)
    all_results["LGBM_MSE_Price"], _ = evaluate_predictions(df, preds_lgb_mse_p, "LGBM_MSE_Price")

    preds_lgb_mse_pn, _ = run_lgbm(df, all_feats, target_col="target_log_ret", calibrate=False)
    all_results["LGBM_MSE_PriceNews"], _ = evaluate_predictions(df, preds_lgb_mse_pn, "LGBM_MSE_PriceNews")
    print("-" * 110)

    # 4. LightGBM on CS-Zscore Return (aligned with Rank-IC, affine calibrated for MSE)
    preds_lgb_csz_p, imp_p = run_lgbm(df, price_feats, target_col="target_csz", calibrate=True)
    all_results["LGBM_CSZ_Price"], dailies_p = evaluate_predictions(df, preds_lgb_csz_p, "LGBM_CSZ_Price")

    preds_lgb_csz_pn, imp_pn = run_lgbm(df, all_feats, target_col="target_csz", calibrate=True)
    all_results["LGBM_CSZ_PriceNews"], dailies_pn = evaluate_predictions(df, preds_lgb_csz_pn, "LGBM_CSZ_PriceNews")
    print("=" * 110)

    print("\nTop 15 Features by Gain (LGBM_CSZ_PriceNews):")
    for feat, gain in imp_pn.head(15).items():
        tag = "[NEWS]" if feat in news_feats else "[PRC] "
        print(f"  {tag} {feat:28s}: {gain:,.1f}")

    # Save results & plot
    with open(RESULTS_DIR / "baseline_tabular_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    imp_pn.to_csv(RESULTS_DIR / "lgbm_csz_feature_importance.csv", header=["gain"])
    plot_daily_ic_panels(dailies_pn, "LGBM_CSZ_PriceNews", RESULTS_DIR / "lgbm_csz_daily_ic.png")
    print(f"\nSaved tabular baseline results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
