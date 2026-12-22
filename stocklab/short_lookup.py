"""Ordinary-stock correction using resolved outcomes inside the last 15 days."""

import numpy as np
from scipy.stats import rankdata


def rank(x):
    return (((rankdata(x, axis=-1) - 0.5) / x.shape[-1] - 0.5) * np.sqrt(12)).astype(
        "f"
    )


def cases(bars):
    """15 sessions by stock by 8 price fields, sorted oldest to latest.

    Output rows of the case library are (features_j, return_{j+1}), j=0..13.
    The query is row 14. Rank transforms only compare stocks on the same day.
    """
    if bars.ndim != 3 or bars.shape[0] != 15 or bars.shape[-1] != 8:
        raise ValueError("Expected 15 x number of stocks x 8")
    n = bars.shape[1]
    r, o, h, l, w, a, p, tr = bars.transpose(2, 0, 1)
    valid = (tr > 0) & (np.abs(r) < 0.25)
    ret = np.where(valid, r, 0)
    gap = np.where(valid, r + o, 0)
    body = np.where(valid, -o, 0)
    spread = h - l
    tick = 0.01 * np.exp(-p)
    den = spread + 0.5 * tick + 0.0005
    x = np.stack(
        [
            rank(val)
            for val in (
                ret,
                gap,
                body,
                w / den,
                spread / tick,
                a,
                (h + l - 2 * w) / den,
            )
        ],
        -1,
    )
    q = x[-1]
    past = x[:-1].reshape(-1, 7)
    dist = (q * q).sum(1, keepdims=True) + (past * past).sum(1) - 2 * (q @ past.T)
    ok = valid[:-1] & valid[1:]
    kernel = np.exp(-dist / 0.95) * ok.ravel()
    outcomes = np.stack(
        [rank(ret[1:]), rank(gap[1:]), rank(body[1:])], axis=-1
    ).reshape(14 * n, 3)
    return kernel, outcomes, ok


def neighborhood(kernel):
    def normalize(x):
        return x / np.maximum(x.sum(1, keepdims=True), 1e-8)

    return (
        normalize(kernel),
        normalize(np.sqrt(kernel)),
        normalize(kernel[:, -4 * len(kernel) :]),
    )


def lookup(weights, response):
    base, wide, recent = weights
    return np.column_stack(
        (
            base @ response,
            wide @ response[:, 0],
            np.sqrt((base * base).sum(1)),
            recent @ response[-4 * len(base) :, 0],
        )
    )


def contributions(features, ordinary, event, params):
    """Ridge coefficients learned on past out-of-fold errors, never refit here."""
    x = features.astype(float)
    allow = (~event.astype(bool))[:, None]
    if not allow.any():
        return np.zeros_like(x)
    s = rank(ordinary)[:, None].astype(float)

    def mean(a):
        return (a * allow).sum(0) / allow.sum()

    s -= mean(s)
    f = ((x - x.mean(0)) / params["scale"]).clip(-4, 4)
    f -= mean(f)
    f -= s * mean(f * s) / np.maximum(mean(s * s), 0.1)
    return allow * f * (params["coef"] / params["residual_scale"])


def adjust(parts, event, strength=0.6):
    eligible = ~event.astype(bool)
    if not eligible.any():
        return np.zeros(len(event))
    score = parts.sum(1).clip(-4, 4) * eligible
    return eligible * (score - score.sum() / eligible.sum()) * (strength * 1e-4)


def predict_day(bars, peer25, ordinary, event, params, strength=0.6):
    k, y, _ = cases(bars)
    x = lookup(neighborhood(k), y)
    return peer25 + adjust(contributions(x, ordinary, event, params), event, strength)
