"""Leak-free Supervised Chinese Financial News NLP Alpha (strictly <=15:00 CST causal).

Builds:
  1. Deduplicated stock-day Chinese news text (titles + high-relevance summary lead) aligned to (T_{t-1}, T_t].
  2. Strictly Train-only TF-IDF (char 2-4 grams) + L2 Ridge trained to predict next-day CS-Rank return,
     producing Out-of-Fold (5-fold blocked time CV) predictions on Train and strictly causal predictions on Val/Test.
  3. High-signal A-share financial event indicators (earnings/业绩, ADR/H-share, buyback/回购, reduction/减持,
     regulatory/立案/问询, order/中标, rating/研报).
  4. Caches results to `project/outputs/cache/daily_news_nlp_v2.parquet` and prints standalone Val Rank-IC & top phrases.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from src.config import CACHE_DIR, EDA_DIR, LOOKBACK_DAYS
from src.data import align_news_to_trading_day, load_news, load_prices
from src.news_clean import _clean_text_series, deduplicate_news
from src.metrics import compute_daily_metrics

NLP_CACHE_PATH = CACHE_DIR / "daily_news_nlp_v2.parquet"
NLP_DIAG_PATH = EDA_DIR / "news_nlp_diagnostics.json"

# Clean A-share event lexicons (strictly domain priors, zero data leakage)
EVENT_PATTERNS: Dict[str, str] = {
    "ev_earnings_pos": r"预增|大增|同比增|净利增|扭亏|超预期|创历史新高|创新高|快报.*增",
    "ev_earnings_neg": r"预亏|首亏|预减|同比降|同比下降|下滑|亏损|下修|暴雷|商誉减值",
    "ev_buyback_div": r"回购|增持|分红|派息|高送转|中期分红",
    "ev_reduce_pledge": r"减持|质押|解禁|清仓|套现|股东拟减",
    "ev_risk_reg": r"立案|问询函|警示函|监管函|处罚|违规|诉讼|仲裁|ST|退市",
    "ev_order_deal": r"中标|签.*合同|战略合作|大单|获批|获证|投产|量产|重组|并购|收购",
    "ev_adr_hk": r"ADR|港股|H股|美股|北向|南向|沪股通|深股通",
    "ev_broker_noise": r"评级.*买进|维持.*评级|给予.*评级|研报|证券将|目标价",
}



def build_daily_news_nlp(use_cache: bool = True) -> pd.DataFrame:
    """Build or load strictly causal stock-day Chinese news NLP features."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    if use_cache and NLP_CACHE_PATH.exists():
        df = pd.read_parquet(NLP_CACHE_PATH)
        df["clean_ticker"] = df["clean_ticker"].astype(str).str.zfill(6)
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.as_unit("ns").dt.tz_convert("Asia/Shanghai")
        return df

    t0 = time.time()
    print("[NewsNLP] Loading prices & full news text (1.14M rows)...", flush=True)
    prices = load_prices()
    trading_dates = pd.DatetimeIndex(sorted(prices["date"].unique()))

    news = load_news(
        columns=[
            "clean_ticker",
            "ticker_name",
            "newsid",
            "newsts",
            "newstitle",
            "newssummary",
            "relevance",
            "emotionindicator",
            "emotionweight",
        ]
    )
    aligned = align_news_to_trading_day(news, trading_dates)
    print(f"[NewsNLP] Causally aligned {len(aligned):,} news rows in {time.time()-t0:.1f}s", flush=True)

    # 1. Deduplicate near-identical wire pickups within the same (ticker, trading day)
    dedup = deduplicate_news(aligned)
    print(f"[NewsNLP] Deduplicated same-day wire repeats: {len(aligned):,} -> {len(dedup):,} unique stock-day items", flush=True)

    # Build de-identified text (strip all 308 company names + all digits/codes so the event model
    # CANNOT memorize ticker/sector identity and MUST learn genuine financial event semantics!)
    all_names = sorted({str(x).strip() for x in dedup["ticker_name"].dropna().unique() if len(str(x).strip()) >= 2}, key=len, reverse=True)
    name_regex = re.compile("|".join(re.escape(nm) for nm in all_names) + r"|\d+|[A-Za-z]{2,}")

    # 2. Extract domain event indicators on deduplicated titles
    title_str = dedup["newstitle"].fillna("").astype(str)
    rel_arr = dedup["relevance"].fillna(0.0).to_numpy(dtype=np.float32)
    emo = dedup["emotionindicator"].to_numpy()
    pol = np.where(emo == 1, 1.0, np.where(emo == 2, -1.0, 0.0)).astype(np.float32)
    is_high_rel = (rel_arr >= 0.80).astype(np.float32)

    dedup["high_rel_flag"] = is_high_rel
    dedup["high_rel_pol"] = pol * is_high_rel * dedup["emotionweight"].fillna(0.0).to_numpy(dtype=np.float32)

    ev_cols = []
    for ename, pat in EVENT_PATTERNS.items():
        hit = title_str.str.contains(pat, regex=True).astype(np.float32) * rel_arr
        dedup[ename] = hit
        ev_cols.append(ename)

    # 3. Aggregate per (clean_ticker, aligned_date):
    #    - High-relevance text corpus (keep up to top-6 most relevant deduplicated titles + lead summary for rel>=0.75)
    dedup["rank_in_day"] = dedup.groupby(["clean_ticker", "aligned_date"], sort=False).cumcount()
    top_for_text = dedup[dedup["rank_in_day"] < 6].copy()
    # Include cleaned title + first 60 chars of summary only when high relevance (>= 0.80)
    sum_lead = _clean_text_series(top_for_text["newssummary"].fillna("").str.slice(0, 60))
    top_for_text["doc_piece"] = np.where(
        top_for_text["relevance"] >= 0.80,
        top_for_text["title_clean"] + " " + sum_lead,
        top_for_text["title_clean"],
    )

    doc_agg = (
        top_for_text.groupby(["clean_ticker", "aligned_date"], sort=False)["doc_piece"]
        .agg(" ".join)
        .reset_index()
        .rename(columns={"aligned_date": "date", "doc_piece": "day_doc"})
    )
    doc_agg["day_doc_deid"] = doc_agg["day_doc"].str.replace(name_regex, " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()

    agg_dict: Dict[str, Tuple[str, str]] = {
        "news_unique_cnt": ("newsid", "count"),
        "news_highrel_cnt": ("high_rel_flag", "sum"),
        "news_highrel_sent": ("high_rel_pol", "sum"),
    }
    for ec in ev_cols:
        agg_dict[ec] = (ec, "sum")

    stat_agg = (
        dedup.groupby(["clean_ticker", "aligned_date"], sort=False)
        .agg(**agg_dict)
        .reset_index()
        .rename(columns={"aligned_date": "date"})
    )
    daily_nlp = stat_agg.merge(doc_agg, on=["clean_ticker", "date"], how="left")
    daily_nlp["day_doc"] = daily_nlp["day_doc"].fillna("")

    # Attach split & CS-Rank target from prices strictly for Train supervised fitting
    p_meta = prices[["clean_ticker", "date", "split", "is_valid_target", "target_log_ret"]].copy()
    grp_dt = p_meta.groupby("date", sort=False)["target_log_ret"]
    p_meta["target_csrank"] = ((grp_dt.rank(pct=True) - 0.5) * 2.0).fillna(0.0)

    joined = daily_nlp.merge(p_meta, on=["clean_ticker", "date"], how="inner")
    joined = joined.sort_values(["date", "clean_ticker"]).reset_index(drop=True)

    train_valid_mask = ((joined["split"] == "train") & joined["is_valid_target"]).to_numpy()
    print(
        f"[NewsNLP] Fitting leak-free TF-IDF (char 2-4g) + Ridge strictly on {train_valid_mask.sum():,} Train stock-days...",
        flush=True,
    )

    # Fit TF-IDF strictly on Train stock-day documents (both raw-semantic & de-identified pure-event!)
    vec_char = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=25,
        max_df=0.45,
        max_features=35000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_train_all = vec_char.fit_transform(joined.loc[train_valid_mask, "day_doc"])
    X_all = vec_char.transform(joined["day_doc"])
    y_train_all = joined.loc[train_valid_mask, "target_csrank"].to_numpy(dtype=np.float64)

    vec_deid = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        min_df=25,
        max_df=0.35,
        max_features=30000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_tr_deid = vec_deid.fit_transform(joined.loc[train_valid_mask, "day_doc_deid"])
    X_all_deid = vec_deid.transform(joined["day_doc_deid"])

    # Demean target per stock inside Train for pure dynamic event model (removes static stock bias!)
    stock_tr_mean = joined.loc[train_valid_mask].groupby("clean_ticker")["target_csrank"].transform("mean")
    joined["target_csrank_demeaned"] = joined["target_csrank"]
    joined.loc[train_valid_mask, "target_csrank_demeaned"] = (
        joined.loc[train_valid_mask, "target_csrank"].to_numpy() - stock_tr_mean.to_numpy()
    )

    # 4. Generate strictly Out-of-Fold (5-fold chronological blocks) text alpha on Train
    train_dates_sorted = sorted(joined.loc[train_valid_mask, "date"].unique())
    n_folds = 5
    fold_bounds = np.array_split(train_dates_sorted, n_folds)

    oof_pred = np.zeros(len(joined), dtype=np.float64)
    oof_pred_strong = np.zeros(len(joined), dtype=np.float64)
    oof_deid = np.zeros(len(joined), dtype=np.float64)
    train_date_series = joined["date"]

    for val_dates_f in fold_bounds:
        val_set = set(val_dates_f)
        in_fold_val = train_valid_mask & train_date_series.isin(val_set).to_numpy()
        in_fold_tr = train_valid_mask & (~train_date_series.isin(val_set).to_numpy())

        m1 = Ridge(alpha=300.0, random_state=42)
        m1.fit(X_all[in_fold_tr], joined.loc[in_fold_tr, "target_csrank"].to_numpy(dtype=np.float64))
        oof_pred[in_fold_val] = m1.predict(X_all[in_fold_val])

        m2 = Ridge(alpha=1500.0, random_state=42)
        m2.fit(X_all[in_fold_tr], joined.loc[in_fold_tr, "target_csrank"].to_numpy(dtype=np.float64))
        oof_pred_strong[in_fold_val] = m2.predict(X_all[in_fold_val])

        m3 = Ridge(alpha=1000.0, random_state=42)
        m3.fit(X_all_deid[in_fold_tr], joined.loc[in_fold_tr, "target_csrank_demeaned"].to_numpy(dtype=np.float64))
        oof_deid[in_fold_val] = m3.predict(X_all_deid[in_fold_val])

    # Fit final Ridge on ALL Train valid rows to predict Val & Test (strictly zero leakage!)
    full_m1 = Ridge(alpha=300.0, random_state=42).fit(X_train_all, y_train_all)
    full_m2 = Ridge(alpha=1500.0, random_state=42).fit(X_train_all, y_train_all)
    full_m3 = Ridge(alpha=1000.0, random_state=42).fit(
        X_tr_deid, joined.loc[train_valid_mask, "target_csrank_demeaned"].to_numpy(dtype=np.float64)
    )

    non_train_mask = ~train_valid_mask
    oof_pred[non_train_mask] = full_m1.predict(X_all[non_train_mask])
    oof_pred_strong[non_train_mask] = full_m2.predict(X_all[non_train_mask])
    oof_deid[non_train_mask] = full_m3.predict(X_all_deid[non_train_mask])

    joined["news_text_alpha"] = oof_pred.astype(np.float32)
    joined["news_text_alpha_reg"] = oof_pred_strong.astype(np.float32)
    joined["news_text_alpha_abs"] = np.abs(oof_pred_strong).astype(np.float32)
    joined["news_event_alpha_deid"] = oof_deid.astype(np.float32)

    # Extract top learned PURE DE-IDENTIFIED bullish & bearish Chinese event phrases!
    vocab_d = np.array(vec_deid.get_feature_names_out())
    coefs_d = full_m3.coef_
    top_pos_d = [(str(vocab_d[i]).strip(), round(float(coefs_d[i]), 5)) for i in np.argsort(coefs_d)[-25:][::-1]]
    top_neg_d = [(str(vocab_d[i]).strip(), round(float(coefs_d[i]), 5)) for i in np.argsort(coefs_d)[:25]]

    print("\n=== Top 15 PURE De-Identified Event Bullish Phrases (Stock-Demeaned, Train-Only) ===")
    print("  " + ", ".join(f"{w}({c:+.4f})" for w, c in top_pos_d[:15]))
    print("=== Top 15 PURE De-Identified Event Bearish Phrases (Stock-Demeaned, Train-Only) ===")
    print("  " + ", ".join(f"{w}({c:+.4f})" for w, c in top_neg_d[:15]))

    out_cols = [
        "clean_ticker",
        "date",
        "news_unique_cnt",
        "news_highrel_cnt",
        "news_highrel_sent",
        "news_text_alpha",
        "news_text_alpha_reg",
        "news_text_alpha_abs",
        "news_event_alpha_deid",
    ] + ev_cols
    out_df = joined[out_cols].copy()
    out_df.to_parquet(NLP_CACHE_PATH, index=False)

    # Check standalone Rank-IC on full panel (Train OOF vs Val — Test stays LOCKED!)
    panel_chk = prices[["clean_ticker", "date", "split", "is_valid_target", "target_log_ret"]].merge(
        out_df, on=["clean_ticker", "date"], how="left"
    )
    for c in ["news_text_alpha_reg", "news_event_alpha_deid", "news_highrel_sent", "ev_earnings_pos", "ev_earnings_neg"]:
        panel_chk[c] = panel_chk[c].fillna(0.0)
    g = panel_chk.groupby("clean_ticker", sort=False)
    panel_chk["news_text_alpha_5d"] = g["news_text_alpha_reg"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    panel_chk["news_event_deid_5d"] = g["news_event_alpha_deid"].transform(lambda s: s.rolling(5, min_periods=1).mean())

    diag_ic = {}
    print("\n=== Standalone News NLP Factor Rank-IC (Train OOF vs Val | Test LOCKED) ===")
    for col in [
        "news_text_alpha_reg",
        "news_text_alpha_5d",
        "news_event_alpha_deid",
        "news_event_deid_5d",
        "news_highrel_sent",
        "ev_earnings_pos",
        "ev_earnings_neg",
    ]:
        row = {}
        for sp in ("train", "val"):
            sub = panel_chk[(panel_chk["split"] == sp) & panel_chk["is_valid_target"]]
            m, _ = compute_daily_metrics(sub, pred_col=col, target_col="target_log_ret")
            row[f"{sp}_rank_ic"] = m["mean_rank_ic"]
            row[f"{sp}_icir"] = m["rank_icir"]
        diag_ic[col] = row
        print(
            f"  {col:24s} | Train-OOF IC={row['train_rank_ic']:+.4f} (ICIR={row['train_icir']:+.3f}) "
            f"| Val IC={row['val_rank_ic']:+.4f} (ICIR={row['val_icir']:+.3f})"
        )

    NLP_DIAG_PATH.write_text(
        json.dumps(
            {
                "n_train_docs": int(train_valid_mask.sum()),
                "top_deid_bullish_phrases": top_pos_d,
                "top_deid_bearish_phrases": top_neg_d,
                "standalone_ic": diag_ic,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[NewsNLP] Saved cached NLP features to {NLP_CACHE_PATH} in {time.time()-t0:.1f}s", flush=True)
    return out_df


if __name__ == "__main__":
    build_daily_news_nlp(use_cache=False)
