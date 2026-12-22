"""Optional reproduction of the existing graph-aware order. No current event labels or saved predictions."""

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import rankdata


def z(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-7)


def rk(x):
    return (rankdata(x, axis=1).astype("f") - 0.5) / x.shape[1] * 2 - 1


def polarity(splits):
    files = [splits / x for x in ("train", "val", "test")]
    p = pd.concat(
        [
            pd.read_csv(
                x / "prices.csv",
                usecols=["date", "clean_ticker"],
                parse_dates=["date"],
                dtype={"clean_ticker": str},
            )
            for x in files
        ]
    )
    dates = pd.DatetimeIndex(sorted(p.date.unique()))
    tickers = pd.Index(sorted(p.clean_ticker.unique()))
    cols = [
        "newsts",
        "newsid",
        "clean_ticker",
        "emotionindicator",
        "relevance",
        "emotionweight",
    ]
    q = (
        pd.concat([pd.read_parquet(x / "news.parquet", columns=cols) for x in files])
        .sort_values("newsts")
        .drop_duplicates(["clean_ticker", "newsid"])
    )
    ts = q.newsts.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    t = dates.searchsorted(ts)
    i = tickers.get_indexer(q.clean_ticker)
    valid = (i >= 0) & (t < len(dates))
    rows = t[valid] * len(tickers) + i[valid]

    def total(value):
        return np.bincount(
            rows,
            weights=np.asarray(value, float)[valid],
            minlength=len(tickers) * len(dates),
        ).reshape(len(dates), len(tickers))

    signed = np.choose(q.emotionindicator.astype(int), [0, 1, -1]) * q.emotionweight
    return (total(q.relevance * signed) / (total(q.relevance) + 0.5))[14:-1].astype("f")


def descriptors(obs, news):
    r, v, o, h, l, w, a, p, tr = obs.transpose(2, 0, 1)

    def roll(x):
        return np.lib.stride_tricks.sliding_window_view(x, 15, axis=0)

    width = h - l
    tick = 0.01 * np.exp(-p)
    rel = roll(r) - roll(r).mean(1, keepdims=True)
    sigma = np.sqrt(np.mean(rel**2, axis=2) + 0.000025)
    qty = roll(a)
    vr = qty - qty.mean(2, keepdims=True)
    table = [
        rk((tick / (width + tick + 0.0008))[14:]),
        -rk(sigma),
        -rk(roll(np.minimum(o, 0) - l)[:, :, -6:].mean(2)),
        -rk(p[14:]),
        -rk(roll(width)[:, :, -6:].mean(2)),
        rk((-w / (width + 0.001))[14:]),
        rk(r[14:]),
        rk(vr[:, :, -1]),
        rk(news),
    ]
    return np.stack(table, axis=2), z(rk(vr[:, :, -3:].mean(2)))


def order(obs, train, model_dir, raw):
    # The handoff includes the exact result of polarity(splits) at each close.
    with np.load(model_dir / "features.npz") as inputs:
        x, activity = descriptors(obs, inputs["sentiment"])
    hist = train.astype("f")
    n = len(hist)
    g = dict(np.load(model_dir / "relations" / "graphs.npz"))
    y = np.nan_to_num(hist).clip(-0.15, 0.15)
    y -= y.mean(1, keepdims=True)
    corr = np.corrcoef(y.T)
    np.fill_diagonal(corr, -2)
    edges = softmax(
        np.log(softmax(corr / 0.09, axis=1) + 1e-12)
        + g["common"]
        + g["business"]
        + 0.5 * g["sector"],
        axis=1,
    )
    delta = x - edges @ x
    rng = np.random.default_rng(333)
    w = rng.normal(0, 0.75, (x.shape[-1], 256)).astype("f")
    features = delta @ w
    features = np.concatenate([np.sin(features), np.cos(features)], 2)
    A = features[:n].reshape(-1, 512)
    q = (rankdata(hist, axis=1, nan_policy="omit") - 0.5) / np.isfinite(hist).sum(
        1, keepdims=True
    )
    Y = np.nan_to_num(((q - 0.5) * 3.46).astype("f")).ravel()
    fit = np.linalg.solve(A.T @ A + np.eye(A.shape[1]) * len(A) * 0.4, A.T @ Y)
    peer = z(features[n:] @ fit)
    return z(raw) + 0.3 * peer - 0.12 * activity[n:]
