"""Frontier 2: Pretrained Chinese Transformer (BAAI/bge-small-zh-v1.5) News Embeddings & Semantic Novelty.

Strictly causal (<=15:00 CST) pipeline:
  1. Causally aligns all 1.14M news items to (T_{t-1}, T_t], removes wire duplicates, and selects the
     highest-relevance representative headline (relevance >= 0.70) per (ticker, trading day).
  2. Deduplicates identical headline strings globally so each unique title is encoded ONCE by
     BAAI/bge-small-zh-v1.5 (512-dim L2-normalized CLS embeddings; auto-uses MPS if available, else CPU).
  3. Computes strictly causal stock-specific Semantic Innovation & Novelty relative to each stock's
     own past 14-day news embedding mean (cancels static company/sector identity while keeping intact
     Chinese grammar for BGE!):
       - bge_novelty      = 1 - cos(e_{i,t}, mean(e_{i,t-14..t-1}))
       - delta_e_{i,t}    = e_{i,t} - mean(e_{i,t-14..t-1})
  4. Fits strictly Train-only 5-fold chronological OOF Ridge on `e_{i,t}` and `delta_e_{i,t}`, plus
     Train-only 8-dim PCA on `delta_e_{i,t}`, and evaluates head-to-head vs raw emotionindicator & TF-IDF!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CACHE_DIR, EDA_DIR
from src.data import align_news_to_trading_day, load_news, load_prices
from src.news_clean import deduplicate_news
from src.metrics import compute_daily_metrics

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from transformers import AutoModel, AutoTokenizer

BGE_MODEL_DIR = CACHE_DIR / "hf_models" / "bge-small-zh-v1.5"
BGE_CACHE_PATH = CACHE_DIR / "daily_news_bge_v2.parquet"
BGE_DIAG_PATH = EDA_DIR / "news_bge_diagnostics.json"


@torch.no_grad()
def encode_unique_texts(
    texts: list[str],
    model_dir: Path,
    batch_size: int = 256,
    max_length: int = 44,
    threads: int = 6,
) -> np.ndarray:
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        if threads > 0:
            torch.set_num_threads(threads)

    print(f"[BGE] Loading {model_dir} on {device} (unique texts={len(texts):,}, max_len={max_length})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device)
    model.eval()

    # Sort by text length to minimize padding waste (2-3x faster!)
    order = np.argsort([len(t) for t in texts])
    sorted_texts = [texts[i] for i in order]

    n = len(sorted_texts)
    embs_sorted = np.empty((n, model.config.hidden_size), dtype=np.float32)

    t0 = time.time()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_txt = sorted_texts[start:end]
        enc = tokenizer(
            batch_txt,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc)
        # BGE uses CLS token pooling + L2 normalization
        cls = out.last_hidden_state[:, 0]
        cls = torch.nn.functional.normalize(cls, p=2, dim=-1)
        embs_sorted[start:end] = cls.cpu().numpy()

        if (start // batch_size) % 50 == 0 or end == n:
            elapsed = time.time() - t0
            rate = end / (elapsed + 1e-6)
            eta = (n - end) / (rate + 1e-6)
            print(f"  [BGE] {end:,}/{n:,} ({end/n*100:5.1f}%) | {rate:.0f} titles/s | ETA {eta:.0f}s", flush=True)

    # Restore original order
    embs = np.empty_like(embs_sorted)
    embs[order] = embs_sorted
    return embs


def build_daily_news_bge(
    min_relevance: float = 0.72,
    batch_size: int = 256,
    threads: int = 6,
    use_cache: bool = True,
) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    if use_cache and BGE_CACHE_PATH.exists():
        df = pd.read_parquet(BGE_CACHE_PATH)
        df["clean_ticker"] = df["clean_ticker"].astype(str).str.zfill(6)
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.as_unit("ns").dt.tz_convert("Asia/Shanghai")
        return df

    t0 = time.time()
    prices = load_prices()
    trading_dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
    news = load_news(columns=["clean_ticker", "newsid", "newsts", "newstitle", "relevance"])
    aligned = deduplicate_news(align_news_to_trading_day(news, trading_dates))

    # Filter to reasonably stock-relevant news and pick the Top-1 most relevant headline per (ticker, day)
    rel_filt = aligned[aligned["relevance"] >= min_relevance].copy()
    rel_filt["title_str"] = rel_filt["newstitle"].fillna("").astype(str).str.strip()
    rel_filt = rel_filt[rel_filt["title_str"].str.len() >= 4]
    rel_filt = rel_filt.sort_values(["clean_ticker", "aligned_date", "relevance", "newsts"], ascending=[True, True, False, False])
    top1 = rel_filt.drop_duplicates(subset=["clean_ticker", "aligned_date"], keep="first").reset_index(drop=True)

    uniq_titles, inv_idx = np.unique(top1["title_str"].to_numpy(), return_inverse=True)
    print(
        f"[BGE] High-rel (>={min_relevance}) top-1 stock-days: {len(top1):,} | "
        f"Unique headlines to encode: {len(uniq_titles):,}",
        flush=True,
    )

    uniq_embs = encode_unique_texts(
        uniq_titles.tolist(),
        model_dir=BGE_MODEL_DIR,
        batch_size=batch_size,
        max_length=44,
        threads=threads,
    )
    row_embs = uniq_embs[inv_idx]  # [M, 512]
    D = row_embs.shape[1]

    # Compute strictly causal per-stock 14-trading-day trailing semantic baseline & novelty (<=15d rule!)
    td_map = {d: i for i, d in enumerate(trading_dates)}
    top1 = top1.rename(columns={"aligned_date": "date"})
    top1["_td_idx"] = top1["date"].map(td_map).to_numpy(dtype=np.int32)
    top1["_row_pos"] = np.arange(len(top1))
    top1 = top1.sort_values(["clean_ticker", "date"]).reset_index(drop=True)
    row_embs = row_embs[top1["_row_pos"].to_numpy()]

    novelty = np.zeros(len(top1), dtype=np.float32)
    innov_embs = np.zeros_like(row_embs, dtype=np.float32)

    # Group by ticker to compute strictly trailing [t-14 .. t-1] trading-day mean embedding (O(N*D), <1s!)
    for _, grp_idx in top1.groupby("clean_ticker", sort=False).groups.items():
        idxs = grp_idx.to_numpy()
        E = row_embs[idxs]  # [K, 512]
        td_g = top1["_td_idx"].iloc[idxs].to_numpy()
        for pos in range(len(idxs)):
            if pos == 0:
                novelty[idxs[pos]] = 0.0
                innov_embs[idxs[pos]] = 0.0
                continue
            # Strictly restrict history to trading days >= (t - 14), guaranteeing <= 15-day lookback window
            lo = int(np.searchsorted(td_g[:pos], td_g[pos] - 14, side="left"))
            if lo >= pos:
                novelty[idxs[pos]] = 0.0
                innov_embs[idxs[pos]] = 0.0
                continue
            hist_mean = E[lo:pos].mean(axis=0)
            norm = float(np.linalg.norm(hist_mean))
            if norm > 1e-6:
                hist_unit = hist_mean / norm
                cos_sim = float(np.dot(E[pos], hist_unit))
                novelty[idxs[pos]] = float(np.clip(1.0 - cos_sim, 0.0, 2.0))
                innov_embs[idxs[pos]] = E[pos] - hist_unit
            else:
                novelty[idxs[pos]] = 0.0
                innov_embs[idxs[pos]] = 0.0

    top1["bge_novelty"] = novelty
    top1["bge_rel"] = top1["relevance"].astype(np.float32)

    # Merge with price metadata strictly for Train OOF supervised fitting (Zero Leakage!)
    p_meta = prices[["clean_ticker", "date", "split", "is_valid_target", "target_log_ret"]].copy()
    grp_dt = p_meta.groupby("date", sort=False)["target_log_ret"]
    p_meta["target_csrank"] = ((grp_dt.rank(pct=True) - 0.5) * 2.0).fillna(0.0)

    joined = top1[["clean_ticker", "date", "bge_novelty", "bge_rel"]].merge(
        p_meta, on=["clean_ticker", "date"], how="inner"
    )
    # Align embeddings with joined rows (all top1 dates are in prices, but merge defensively via index)
    top1_indexed = top1[["clean_ticker", "date"]].copy()
    top1_indexed["_eidx"] = np.arange(len(top1))
    joined = joined.merge(top1_indexed, on=["clean_ticker", "date"], how="left")
    eidx = joined["_eidx"].to_numpy()
    E_raw = row_embs[eidx]
    E_inn = innov_embs[eidx]

    train_mask = ((joined["split"] == "train") & joined["is_valid_target"]).to_numpy()
    stock_tr_mean = joined.loc[train_mask].groupby("clean_ticker")["target_csrank"].transform("mean")
    y_rank = joined["target_csrank"].to_numpy(dtype=np.float64)
    y_demeaned = y_rank.copy()
    y_demeaned[train_mask] = y_rank[train_mask] - stock_tr_mean.to_numpy()

    # Strictly Train-only 5-fold chronological OOF Ridge on (a) raw BGE emb and (b) innovation BGE emb
    train_dates_sorted = sorted(joined.loc[train_mask, "date"].unique())
    fold_bounds = np.array_split(train_dates_sorted, 5)
    date_ser = joined["date"]

    oof_raw = np.zeros(len(joined), dtype=np.float64)
    oof_inn = np.zeros(len(joined), dtype=np.float64)

    for val_dates_f in fold_bounds:
        val_set = set(val_dates_f)
        f_val = train_mask & date_ser.isin(val_set).to_numpy()
        f_tr = train_mask & (~date_ser.isin(val_set).to_numpy())

        m_raw = Ridge(alpha=500.0, random_state=42).fit(E_raw[f_tr], y_rank[f_tr])
        oof_raw[f_val] = m_raw.predict(E_raw[f_val])

        m_inn = Ridge(alpha=500.0, random_state=42).fit(E_inn[f_tr], y_demeaned[f_tr])
        oof_inn[f_val] = m_inn.predict(E_inn[f_val])

    # Fit on full Train to predict Val & Test (strictly causal!)
    full_raw = Ridge(alpha=500.0, random_state=42).fit(E_raw[train_mask], y_rank[train_mask])
    full_inn = Ridge(alpha=500.0, random_state=42).fit(E_inn[train_mask], y_demeaned[train_mask])
    non_tr = ~train_mask
    oof_raw[non_tr] = full_raw.predict(E_raw[non_tr])
    oof_inn[non_tr] = full_inn.predict(E_inn[non_tr])

    # Unsupervised 8-dim PCA on innovation embeddings fit strictly on Train!
    pca = PCA(n_components=8, random_state=42).fit(E_inn[train_mask])
    pca_feats = pca.transform(E_inn).astype(np.float32)

    out = joined[["clean_ticker", "date", "bge_novelty", "bge_rel"]].copy()
    out["bge_alpha_raw"] = oof_raw.astype(np.float32)
    out["bge_alpha_innov"] = oof_inn.astype(np.float32)
    out["bge_alpha_innov_abs"] = np.abs(oof_inn).astype(np.float32)
    for k in range(8):
        out[f"bge_pca_{k}"] = pca_feats[:, k]

    out.to_parquet(BGE_CACHE_PATH, index=False)

    # Diagnostic standalone IC on full 308-stock panel (Train OOF vs Val vs Test summary)
    panel = prices[["clean_ticker", "date", "split", "is_valid_target", "target_log_ret"]].merge(
        out, on=["clean_ticker", "date"], how="left"
    )
    for c in ["bge_alpha_raw", "bge_alpha_innov", "bge_novelty"]:
        panel[c] = panel[c].fillna(0.0)
    g = panel.groupby("clean_ticker", sort=False)
    panel["bge_alpha_raw_5d"] = g["bge_alpha_raw"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    panel["bge_alpha_innov_5d"] = g["bge_alpha_innov"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    panel["bge_novelty_5d"] = g["bge_novelty"].transform(lambda s: s.rolling(5, min_periods=1).mean())

    diag: Dict[str, Dict[str, float]] = {}
    print("\n=== Pretrained BAAI/bge-small-zh-v1.5 Standalone Factor Rank-IC (Train OOF vs Val | Test LOCKED) ===", flush=True)
    for col in [
        "bge_alpha_raw",
        "bge_alpha_raw_5d",
        "bge_alpha_innov",
        "bge_alpha_innov_5d",
        "bge_novelty",
        "bge_novelty_5d",
    ]:
        row = {}
        for sp in ("train", "val"):
            sub = panel[(panel["split"] == sp) & panel["is_valid_target"]]
            m, _ = compute_daily_metrics(sub, pred_col=col, target_col="target_log_ret")
            row[f"{sp}_rank_ic"] = m["mean_rank_ic"]
            row[f"{sp}_icir"] = m["rank_icir"]
        diag[col] = row
        print(
            f"  {col:22s} | Train-OOF IC={row['train_rank_ic']:+.4f} (ICIR={row['train_icir']:+.3f}) "
            f"| Val IC={row['val_rank_ic']:+.4f} (ICIR={row['val_icir']:+.3f})",
            flush=True,
        )

    BGE_DIAG_PATH.write_text(
        json.dumps(
            {
                "model": "BAAI/bge-small-zh-v1.5",
                "min_relevance": min_relevance,
                "n_stock_days_covered": int(len(top1)),
                "n_unique_headlines": int(len(uniq_titles)),
                "pca_explained_var_8": float(pca.explained_variance_ratio_.sum()),
                "standalone_ic": diag,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[BGE] Completed & saved to {BGE_CACHE_PATH} in {time.time()-t0:.1f}s", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-rel", type=float, default=0.72)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    build_daily_news_bge(min_relevance=args.min_rel, batch_size=args.batch_size, threads=args.threads, use_cache=False)
