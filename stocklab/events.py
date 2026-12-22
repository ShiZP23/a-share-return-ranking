"""Reconstruct the train-only neighbor bank from expanding-window errors."""

import numpy as np
from scipy.special import softmax
from scipy.spatial.distance import cdist
from . import limit_model as lm


def rebuild(data, cut, wide):
    bars = data[:-1]
    obs = lm.observe(bars, wide)
    target = np.where(
        data[15 : 15 + cut, :, 8] > 0, data[15 : 15 + cut, :, 0], np.nan
    ).astype(float)
    eligible = np.isfinite(target) & (abs(target) < 0.25)
    opening = target + bars[15 : 15 + cut, :, 2]
    centered = lm.demean(np.where(eligible, opening, np.nan))
    # Every historical error is measured using the forest available before
    # its own block, preventing training-sample errors from entering the library.
    parts = np.zeros((*obs.state.shape, 2))
    bounds = [126, 204, 282, 360, 438, 516, cut, len(parts)]
    for a, b in zip(bounds, bounds[1:]):
        forest = lm.fit(obs, bars, target[:a], seed=811, trees=512)
        parts[a:b] = lm.forecast(forest, obs, a, b)
    slots = (obs.t >= 126) & (obs.t < cut)
    rows = obs.t[slots]
    stocks = obs.i[slots]
    slots[slots.copy()] = eligible[rows, stocks]
    rows = obs.t[slots]
    stocks = obs.i[slots]
    side = obs.x[slots, 0].astype(float)
    err = (centered[rows, stocks] * side).clip(-0.13, 0.13) - parts[
        rows, stocks, 0
    ] * side
    old = parts[cut:, :, 0] + 0.25 * parts[cut:, :, 1]
    return dict(stored_t=rows, stored_x=obs.x[slots], stored_error=err, old_event=old)


def correct_events(bars, wide, cache):
    # Rebuild T-day inputs, then find similar earlier mistakes of the event expert.
    observed = lm.observe(bars, wide)
    X = observed.x.astype(float)
    ref = cache["stored_x"].astype(float)

    def distance(cols):
        a, b = ref[:, cols], X[:, cols]
        c = np.median(a, axis=0)
        sigma = a.std(0).clip(1e-4)
        scale = lambda u: ((u - c) / sigma).clip(-3, 3)
        return cdist(scale(b), scale(a), "sqeuclidean") / a.shape[1]

    d = 0.65 * distance(list(range(5, 13))) + 0.35 * distance([13, 14])
    d += 0.95 * cdist(X[:, 2:5], ref[:, 2:5], "cityblock")
    d += 0.6 * (X[:, None, 0] != ref[None, :, 0]) + 0.6 * (
        X[:, None, 1] != ref[None, :, 1]
    )
    dates = cache["stored_t"]
    count = np.bincount(dates)
    w = softmax(-2.0 * d - np.log(np.maximum(1, count[dates] / 6)), axis=1)
    correction = (X[:, 0] * (w @ cache["stored_error"])).clip(-0.012, 0.012)
    old = cache["old_event"]
    cov = np.zeros_like(old)
    cov[observed.t, observed.i] = correction
    change = np.where(
        observed.state != 0,
        (old + 0.5 * cov).clip(-0.115, 0.115) - old.clip(-0.115, 0.115),
        0.0,
    )
    return change - change.mean(1, keepdims=True)
