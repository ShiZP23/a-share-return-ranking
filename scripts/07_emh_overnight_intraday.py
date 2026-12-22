"""Direction 1: Overnight vs Intraday Return Decomposition & Counterfactual Post-Close News EMH Proof.

Decomposes next-day log return:
    log(C_{t+1} / C_t) = log(O_{t+1} / C_t) [Overnight Gap] + log(C_{t+1} / O_{t+1}) [Next-Day Intraday]

Runs TWO decisive experiments on Held-Out Test (184 days):
  1. Decomposes WHERE our +0.0731 Champion & baseline models earn their Rank-IC (Overnight vs Intraday).
  2. Counterfactual News Timing Proof (Semi-Strong EMH):
     - Bucket A (Pre-Close, T-1 15:00 ~ T 15:00): strictly known at T close (15:00).
     - Bucket B (Post-Close Overnight, T 15:00 ~ T+1 09:15): strictly known BEFORE T+1 open (09:30)!
     Compares both Raw Emotion and Pretrained BAAI/bge-small-zh-v1.5 predicting:
       (i) Overnight Gap log(O_{t+1} / C_t),
       (ii) Next-Day Intraday log(C_{t+1} / O_{t+1}),
       (iii) Total Close-to-Close log(C_{t+1} / C_t).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CACHE_DIR, OUTPUT_DIR, TIMEZONE
from src.data import load_news, load_prices
from src.metrics import compute_daily_metrics
from src.news_bge import BGE_MODEL_DIR, encode_unique_texts

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


FIG_DIR = OUTPUT_DIR / "presentation" / "figures"
EMH_DIR = OUTPUT_DIR / "research" / "emh_study"


def main() -> None:
    t0 = time.time()
    EMH_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Direction 1: Overnight vs Intraday Decomposition & EMH Counterfactual ===", flush=True)
    prices = load_prices()
    prices = prices.sort_values(["clean_ticker", "date"]).reset_index(drop=True)

    # Compute exact within-split next-day Overnight Gap and Next-Day Intraday Return
    grp = prices.groupby(["split", "clean_ticker"], sort=False)
    next_open = grp["open"].shift(-1)
    next_close = grp["close"].shift(-1)
    prices["y_overnight"] = np.log(next_open / prices["close"])
    prices["y_intraday"] = np.log(next_close / next_open)
    prices["y_total"] = prices["target_log_ret"]

    # Sanity check: y_overnight + y_intraday == y_total
    valid = prices[prices["is_valid_target"]].copy()
    max_err = (valid["y_overnight"] + valid["y_intraday"] - valid["y_total"]).abs().max()
    print(f"Exact decomposition check max |y_overnight + y_intraday - y_total| = {max_err:.3e}", flush=True)

    # --- Part 1: Decompose WHERE our trained models get their +0.0731 Test IC! ---
    preds_root = OUTPUT_DIR / "research" / "predictions"
    wf_tf = pd.read_parquet(OUTPUT_DIR / "research" / "walk_forward" / "wf_dualtf_gated_test.parquet")
    st_tf = pd.read_parquet(preds_root / "s4_03_transformer_csattn_gated_only" / "preds_test.parquet")
    ridge_p = pd.read_parquet(preds_root / "s1_02_ridge_csrank_price" / "preds_test.parquet")
    lgbm_p = pd.read_parquet(preds_root / "s1_03_lgbm_csrank_3seed" / "preds_test.parquet")

    # Build Champion blend
    bl = wf_tf[["date", "clean_ticker", "pred"]].merge(
        st_tf[["date", "clean_ticker", "pred"]].rename(columns={"pred": "pred_s"}),
        on=["date", "clean_ticker"],
    )
    for c in ("pred", "pred_s"):
        g = bl.groupby("date", sort=False)[c]
        bl[c + "_z"] = ((bl[c] - g.transform("mean")) / (g.transform("std") + 1e-8)).fillna(0.0)
    bl["pred"] = 0.5 * bl["pred_z"] + 0.5 * bl["pred_s_z"]

    test_targets = valid[valid["split"] == "test"][["date", "clean_ticker", "y_overnight", "y_intraday", "y_total"]]
    decomp_models = {
        "Ridge_CSRank": ridge_p,
        "LGBM_CSRank": lgbm_p,
        "DualTF_Gate (s4_03)": st_tf,
        "Blend_Static_WF": bl[["date", "clean_ticker", "pred"]],
    }

    print("\n--- Part 1: Model Alpha Decomposition on Held-Out Test (184d) ---", flush=True)
    model_decomp: Dict[str, Dict[str, float]] = {}
    for mname, mdf in decomp_models.items():
        j = mdf[["date", "clean_ticker", "pred"]].merge(test_targets, on=["date", "clean_ticker"], how="inner")
        row = {}
        for tcol in ("y_overnight", "y_intraday", "y_total"):
            sm, _ = compute_daily_metrics(j, pred_col="pred", target_col=tcol)
            row[tcol] = sm["mean_rank_ic"]
            row[tcol + "_icir"] = sm["rank_icir"]
        model_decomp[mname] = row
        print(
            f"  {mname:22s} | Overnight Gap IC={row['y_overnight']:+.4f} (IR {row['y_overnight_icir']:+.2f}) "
            f"| Next-Day Intraday IC={row['y_intraday']:+.4f} (IR {row['y_intraday_icir']:+.2f}) "
            f"| Total C2C IC={row['y_total']:+.4f}",
            flush=True,
        )

    # --- Part 2: Counterfactual News Timing Proof (Pre-Close vs Post-Close Overnight News!) ---
    print("\n--- Part 2: Counterfactual News Timing (Pre-Close <=15:00 vs Post-Close 15:00~09:15) ---", flush=True)
    trading_dates = pd.DatetimeIndex(sorted(prices["date"].unique())).as_unit("ns")
    # For each trading day t (T_t = date_t 15:00:00):
    #   - Pre-close bucket for day t:            (T_{t-1}, T_t]
    #   - Post-close overnight bucket for day t: (T_t, Open_{t+1} - 15min]  (i.e. T_t 15:00:00 < ts <= date_{t+1} 09:15:00)
    close_ns = trading_dates.tz_convert("UTC").asi8
    next_open_dates = pd.DatetimeIndex(
        [d.normalize() + pd.Timedelta(hours=9, minutes=15) for d in trading_dates]
    ).as_unit("ns")
    open_ns = next_open_dates.tz_convert("UTC").asi8  # open_ns[t+1] is T+1 09:15:00 CST

    news = load_news(columns=["clean_ticker", "newsid", "newsts", "newstitle", "relevance", "emotionindicator", "emotionweight"])
    news_ns = news["newsts"].dt.as_unit("ns").dt.tz_convert("UTC").astype("int64").to_numpy()

    # Map every news item to next market close k: T_{k-1} < ts <= T_k
    idx = np.searchsorted(close_ns, news_ns, side="left")
    keep = (idx >= 1) & (idx < len(trading_dates))
    nf = news.loc[keep].copy()
    k_arr = idx[keep]
    ns_kept = news_ns[keep]

    # A news item with T_{k-1} < ts <= T_k:
    #   - If ts <= Open_k (09:15 on day k): it is POST-CLOSE OVERNIGHT news for day (k-1) -> predicting day k open/close!
    #   - If ts >  Open_k (09:15 ~ 15:00 on day k): it is INTRADAY news during day k (already priced by day k 15:00 close!).
    is_overnight_for_prev = ns_kept <= open_ns[k_arr]
    nf["bucket_preclose_date"] = trading_dates[k_arr]       # Strictly causal at day k 15:00 close
    nf["bucket_postclose_date"] = trading_dates[k_arr - 1]  # Post-close overnight news AFTER day (k-1) 15:00, BEFORE day k 09:15!
    nf["is_postclose_overnight"] = is_overnight_for_prev

    emo = nf["emotionindicator"].to_numpy()
    pol = np.where(emo == 1, 1.0, np.where(emo == 2, -1.0, 0.0)).astype(np.float32)
    nf["wsent"] = pol * nf["relevance"].fillna(0.0).to_numpy(dtype=np.float32) * nf["emotionweight"].fillna(0.0).to_numpy(dtype=np.float32)

    # 2A. Raw Emotion aggregation for Pre-Close (strictly <= T 15:00) vs Post-Close Overnight (T 15:00 ~ T+1 09:15)
    pre_emo = nf.groupby(["clean_ticker", "bucket_preclose_date"], sort=False)["wsent"].sum().reset_index().rename(
        columns={"bucket_preclose_date": "date", "wsent": "pre_emo_sum"}
    )
    post_only = nf[nf["is_postclose_overnight"]].copy()
    print(
        f"Total news in post-close overnight window (T 15:00 ~ T+1 09:15): {len(post_only):,} ({len(post_only)/len(nf)*100:.1f}% of all news)",
        flush=True,
    )
    post_emo = post_only.groupby(["clean_ticker", "bucket_postclose_date"], sort=False)["wsent"].sum().reset_index().rename(
        columns={"bucket_postclose_date": "date", "wsent": "post_emo_sum"}
    )

    # 2B. Pretrained BAAI/bge-small-zh-v1.5 on Post-Close Overnight Top-1 High-Rel Headlines (>= 0.72)
    #     (Strictly Train-only Ridge predicting Overnight Gap & Total Return, evaluated on Held-Out Test!)
    post_hr = post_only[post_only["relevance"] >= 0.72].copy()
    post_hr["title_str"] = post_hr["newstitle"].fillna("").astype(str).str.strip()
    post_hr = post_hr[post_hr["title_str"].str.len() >= 4]
    post_hr = post_hr.sort_values(["clean_ticker", "bucket_postclose_date", "relevance", "newsts"], ascending=[True, True, False, False])
    post_top1 = post_hr.drop_duplicates(subset=["clean_ticker", "bucket_postclose_date"], keep="first").reset_index(drop=True)
    post_top1 = post_top1.rename(columns={"bucket_postclose_date": "date"})

    uniq_t, inv_i = np.unique(post_top1["title_str"].to_numpy(), return_inverse=True)
    print(f"Encoding {len(uniq_t):,} unique post-close overnight headlines with BGE-small-zh...", flush=True)
    uniq_e = encode_unique_texts(uniq_t.tolist(), model_dir=BGE_MODEL_DIR, batch_size=256, max_length=44, threads=6)
    E_post = uniq_e[inv_i]

    # Attach targets strictly on Train to fit Train-only BGE Ridge for Overnight Gap & Total Return
    meta = valid[["clean_ticker", "date", "split", "y_overnight", "y_intraday", "y_total"]].copy()
    for tcol in ("y_overnight", "y_intraday", "y_total"):
        g = meta.groupby("date", sort=False)[tcol]
        meta[tcol + "_rank"] = ((g.rank(pct=True) - 0.5) * 2.0).fillna(0.0)

    post_j = post_top1[["clean_ticker", "date"]].copy()
    post_j["_eidx"] = np.arange(len(post_top1))
    post_j = post_j.merge(meta, on=["clean_ticker", "date"], how="inner")
    tr_m = (post_j["split"] == "train").to_numpy()
    E_j = E_post[post_j["_eidx"].to_numpy()]

    # Fit strictly on Train predicting Overnight Gap Rank & Total Return Rank
    m_ov = Ridge(alpha=500.0, random_state=42).fit(E_j[tr_m], post_j.loc[tr_m, "y_overnight_rank"].to_numpy())
    m_tot = Ridge(alpha=500.0, random_state=42).fit(E_j[tr_m], post_j.loc[tr_m, "y_total_rank"].to_numpy())
    post_j["post_bge_ov"] = m_ov.predict(E_j).astype(np.float32)
    post_j["post_bge_tot"] = m_tot.predict(E_j).astype(np.float32)

    # Also load pre-close BGE (strictly <= T 15:00) for exact apples-to-apples comparison
    pre_bge = pd.read_parquet(CACHE_DIR / "daily_news_bge_v2.parquet")
    pre_bge["clean_ticker"] = pre_bge["clean_ticker"].astype(str).str.zfill(6)
    pre_bge["date"] = pd.to_datetime(pre_bge["date"], utc=True).dt.as_unit("ns").dt.tz_convert(TIMEZONE)

    panel = valid[valid["split"] == "test"][["clean_ticker", "date", "y_overnight", "y_intraday", "y_total"]].copy()
    panel = panel.merge(pre_emo, on=["clean_ticker", "date"], how="left")
    panel = panel.merge(post_emo, on=["clean_ticker", "date"], how="left")
    panel = panel.merge(pre_bge[["clean_ticker", "date", "bge_alpha_raw", "bge_alpha_innov"]], on=["clean_ticker", "date"], how="left")
    panel = panel.merge(post_j[["clean_ticker", "date", "post_bge_ov", "post_bge_tot"]], on=["clean_ticker", "date"], how="left")
    for c in ("pre_emo_sum", "post_emo_sum", "bge_alpha_raw", "bge_alpha_innov", "post_bge_ov", "post_bge_tot"):
        panel[c] = panel[c].fillna(0.0)

    emh_table: Dict[str, Dict[str, float]] = {}
    print("\n=== Counterfactual News Timing Results on Held-Out Test (184 Days) ===", flush=True)
    print(f"{'News Signal & Timing':32s} | {'Overnight Gap IC':18s} | {'Next Intraday IC':18s} | {'Total C2C IC':18s}", flush=True)
    print("-" * 96, flush=True)
    for lbl, col in [
        ("Pre-Close Emotion (<=15:00)", "pre_emo_sum"),
        ("Post-Close Emotion (15:00-09:15)", "post_emo_sum"),
        ("Pre-Close BGE Raw (<=15:00)", "bge_alpha_raw"),
        ("Pre-Close BGE Innov (<=15:00)", "bge_alpha_innov"),
        ("Post-Close BGE->Gap (15:00-09:15)", "post_bge_ov"),
        ("Post-Close BGE->C2C (15:00-09:15)", "post_bge_tot"),
    ]:
        row = {}
        for tcol in ("y_overnight", "y_intraday", "y_total"):
            sm, _ = compute_daily_metrics(panel, pred_col=col, target_col=tcol)
            row[tcol] = sm["mean_rank_ic"]
            row[tcol + "_icir"] = sm["rank_icir"]
        emh_table[lbl] = row
        print(
            f"{lbl:32s} | {row['y_overnight']:+.4f} (IR {row['y_overnight_icir']:+.2f}) "
            f"| {row['y_intraday']:+.4f} (IR {row['y_intraday_icir']:+.2f}) "
            f"| {row['y_total']:+.4f} (IR {row['y_total_icir']:+.2f})",
            flush=True,
        )

    (EMH_DIR / "emh_study_summary.json").write_text(
        json.dumps({"model_decomp": model_decomp, "news_counterfactual": emh_table}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Generate 2-panel publication figure (Fig 6)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4))

    # Panel A: Model Alpha Decomposition (Overnight Gap vs Next-Day Intraday vs Total C2C)
    m_keys = list(model_decomp.keys())
    x = np.arange(len(m_keys))
    w = 0.26
    ov_v = [model_decomp[k]["y_overnight"] for k in m_keys]
    in_v = [model_decomp[k]["y_intraday"] for k in m_keys]
    to_v = [model_decomp[k]["y_total"] for k in m_keys]

    ax1.bar(x - w, ov_v, width=w, color="#dd6b20", label="Overnight Gap log(O_{t+1}/C_t)")
    ax1.bar(x, in_v, width=w, color="#3182ce", label="Next-Day Intraday log(C_{t+1}/O_{t+1})")
    ax1.bar(x + w, to_v, width=w, color="#1a365d", label="Total C2C log(C_{t+1}/C_t)")
    for xi, a, b, c in zip(x, ov_v, in_v, to_v):
        ax1.text(xi - w, a + 0.0015, f"{a:.3f}", ha="center", va="bottom", fontsize=7.6)
        ax1.text(xi, b + 0.0015, f"{b:.3f}", ha="center", va="bottom", fontsize=7.6)
        ax1.text(xi + w, c + 0.0015, f"{c:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Ridge\nCSRank", "LGBM\nCSRank", "DualTF+Gate\n(s4_03)", "Static+WF\nChampion"], fontsize=9)
    ax1.set_ylabel("Held-Out Test Daily Mean Rank-IC")
    ax1.set_ylim(0, 0.095)
    ax1.set_title("A. Where Does +0.0731 Come From? (Overnight vs Intraday)")
    ax1.grid(axis="y", alpha=0.35)
    ax1.legend(fontsize=8.2, loc="upper left")

    # Panel B: Counterfactual News Timing Proof (Pre-Close vs Post-Close Overnight News)
    c_keys = [
        ("Pre-Close Emotion (<=15:00)", "Pre-Close\nEmotion\n(<=15:00)"),
        ("Post-Close Emotion (15:00-09:15)", "Post-Close\nEmotion\n(15:00-09:15)"),
        ("Pre-Close BGE Innov (<=15:00)", "Pre-Close\nBGE Innov\n(<=15:00)"),
        ("Post-Close BGE->Gap (15:00-09:15)", "Post-Close\nBGE\n(15:00-09:15)"),
    ]
    x2 = np.arange(len(c_keys))
    w2 = 0.26
    ov2 = [emh_table[k]["y_overnight"] for k, _ in c_keys]
    in2 = [emh_table[k]["y_intraday"] for k, _ in c_keys]
    to2 = [emh_table[k]["y_total"] for k, _ in c_keys]

    ax2.bar(x2 - w2, ov2, width=w2, color="#dd6b20", label="Overnight Gap log(O_{t+1}/C_t)")
    ax2.bar(x2, in2, width=w2, color="#3182ce", label="Next-Day Intraday log(C_{t+1}/O_{t+1})")
    ax2.bar(x2 + w2, to2, width=w2, color="#1a365d", label="Total C2C log(C_{t+1}/C_t)")
    for xi, a, b, c in zip(x2, ov2, in2, to2):
        ax2.text(xi - w2, a + (0.0012 if a >= 0 else -0.003), f"{a:+.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if abs(a) > 0.02 else "normal")
        ax2.text(xi, b + (0.0012 if b >= 0 else -0.003), f"{b:+.3f}", ha="center", va="bottom", fontsize=7.3)
        ax2.text(xi + w2, c + (0.0012 if c >= 0 else -0.003), f"{c:+.3f}", ha="center", va="bottom", fontsize=7.5)
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in c_keys], fontsize=8.5)
    ax2.set_ylabel("Held-Out Test Daily Mean Rank-IC")
    ax2.set_title("B. EMH Proof: Pre-Close (Priced In) vs Post-Close Overnight News")
    ax2.grid(axis="y", alpha=0.35)
    ax2.legend(fontsize=8.2, loc="upper left")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_emh_overnight_vs_intraday.png", dpi=180)
    plt.close(fig)
    print(f"\nSaved Fig 6 & EMH study summary to {EMH_DIR} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
