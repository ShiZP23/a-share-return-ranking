"""Price-only event forecaster. This file does not read datasets or score predictions."""

from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from scipy.stats import rankdata

FEATURES = (
    "direction",
    "wide_board",
    "close_limit",
    "locked",
    "touch",
    "return",
    "opening_gap",
    "vwap_gap",
    "range",
    "amount_change",
    "amount_surge",
    "streak",
    "past_volatility",
    "market_return",
    "market_dispersion",
)


def demean(x):
    return x - np.nanmean(x, axis=1, keepdims=True)


def unit(x):
    return demean(x) / (np.nanstd(x, axis=1, keepdims=True) + 1e-7)


def range_factor(obs):
    """Negative within-day rank of high minus low in cents, with average ties."""
    high, low, close = obs[14:, :, 3], obs[14:, :, 4], np.exp(obs[14:, :, 7])
    spread = np.rint(close * (np.exp(high) - np.exp(low)) * 100)
    return -unit(rankdata(spread, axis=1))


def price_score(master_scores, obs, weight=0.30):
    return unit(unit(master_scores) + weight * range_factor(obs)) * 0.00058


def classify(obs, board):
    """Approximate the nominal daily price band using the previous price and a one-cent tick."""
    # Keep the legacy calculation at float64 for tick rounding, even for boolean flags.
    board = np.asarray(board, dtype=np.float64)
    r, _, _, h, l, _, _, price, tr = obs.transpose(2, 0, 1)
    limit = 0.1 + 0.1 * board[None]
    previous = np.exp(price - r)
    top = np.round(previous * (1 + limit) + 0.000001, 2)
    bottom = np.round(previous * (1 - limit) + 0.000001, 2)
    up = np.abs(np.exp(price) - top) < 0.005
    down = np.abs(np.exp(price) - bottom) < 0.005
    hi = np.abs(np.exp(price + h) - top) < 0.005
    lo = np.abs(np.exp(price + l) - bottom) < 0.005
    locked = h - l < 0.0002
    fraction = np.expm1(r) / limit
    active = (tr > 0) & (np.abs(fraction) < 1.035)
    return (
        np.select(
            [
                locked & up,
                locked & down,
                up,
                down,
                hi,
                lo,
                fraction > 0.65,
                fraction < -0.65,
            ],
            [9, 10, 1, 2, 3, 4, 5, 6],
            0,
        )
        * active
    ).astype("i1")


@dataclass
class Events:
    state: np.ndarray
    t: np.ndarray
    i: np.ndarray
    x: np.ndarray


def observe(obs, board):
    """One feature row for each eligible stock at forecast origin T. No labels."""
    board = np.asarray(board, dtype=np.float64)
    state = classify(obs, board)
    r, _, o, h, l, w, a, _, _ = obs.transpose(2, 0, 1)
    t, i = np.where(state[14:] != 0)
    today = t + 14

    def now(v):
        return v[today, i]

    def past(v):
        return np.lib.stride_tricks.sliding_window_view(v, 15, axis=0)[t, i, :-1]

    kind = now(state)
    s = np.where(kind % 2 == 1, 1, -1)
    band = (0.1 + 0.1 * board)[i]
    scale = np.abs(np.log1p(s * band))
    prior = past(state)
    recent = (np.isin(prior, [1, 9]).astype("f") - np.isin(prior, [2, 10])) * s[:, None]
    streak = np.cumprod(recent[:, ::-1] > 0, axis=1).sum(1)
    volumes = past(a)
    x = np.column_stack(
        [
            s,
            band > 0.15,
            np.isin(kind, [1, 2, 9, 10]),
            kind >= 9,
            np.isin(kind, [3, 4]),
            now(r) * s / scale,
            now(r + o) * s / scale,
            -now(w) * s / scale,
            now(h - l) / scale,
            (now(a) - volumes[:, -1]).clip(-4, 4),
            (now(a) - np.median(volumes, 1)).clip(-4, 4),
            streak,
            np.maximum(0.005, (past(r) * s[:, None]).std(1)),
            r.mean(1)[today] * s,
            r.std(1)[today],
        ]
    ).astype("f")
    assert x.shape == (len(t), len(FEATURES)) and np.isfinite(x).all()
    return Events(state[14:], t, i, x)


def fit(
    events,
    obs,
    targets,
    *,
    seed=811,
    trees=512,
    leaf=9,
    depth=8,
    columns=None,
    mirrored=True,
    objective="pair",
    date_balance=False,
    permute=False
):
    """targets is explicitly the prefix of observed training returns, masked on non-trades."""
    n = len(targets)
    active = np.isfinite(targets) & (abs(targets) < 0.25)
    gap = targets + obs[15 : 15 + n, :, 2]
    intraday = targets - gap
    labels = np.stack(
        [demean(np.where(active, v, np.nan)) for v in [gap, intraday]], axis=2
    )
    m = events.t < n
    t = events.t[m]
    i = events.i[m]
    x = events.x[m]
    y = labels[t, i]
    if mirrored:
        y = y * x[:, 0:1]
    eligible = np.isfinite(y).all(1)
    y = y[eligible].clip(-0.13, 0.13)
    if permute:
        rng = np.random.default_rng(seed)
        codes = events.state[t, i][eligible]
        for c in np.unique(codes):
            rows = np.flatnonzero(codes == c)
            y[rows] = y[rng.permutation(rows)]
    if objective == "total":
        y = y.sum(1)
    if objective == "gap":
        y = y[:, 0]
    if objective == "discount":
        y = y[:, 0] + 0.25 * y[:, 1]
    weights = None
    if date_balance:
        count = np.bincount(t[eligible], minlength=n)
        weights = np.minimum(1, 10.0 / count[t[eligible]])
    cols = np.arange(x.shape[1]) if columns is None else np.asarray(columns)
    reg = ExtraTreesRegressor(
        n_estimators=trees,
        max_features=0.70,
        max_depth=depth,
        min_samples_leaf=leaf,
        random_state=seed,
        n_jobs=2,
    )
    reg.fit(x[eligible][:, cols], y, sample_weight=weights)
    return reg, cols, mirrored


def forecast(fit_result, events, start, stop):
    """Each predicted component is in native log-return units."""
    reg, cols, mirrored = fit_result
    which = (events.t >= start) & (events.t < stop)
    out = np.zeros((stop - start, events.state.shape[1], reg.n_outputs_))
    if np.any(which):
        x = events.x[which]
        q = reg.predict(x[:, cols]).reshape(len(x), reg.n_outputs_)
        if mirrored:
            q *= x[:, 0:1]
        out[events.t[which] - start, events.i[which]] = q
    return out


def combine(ordinary, state, components, weight=0.25):
    event_prediction = components[:, :, 0].copy()
    if components.shape[2] > 1:
        event_prediction += weight * components[:, :, 1]
    return demean(np.where(state != 0, event_prediction.clip(-0.115, 0.115), ordinary))
