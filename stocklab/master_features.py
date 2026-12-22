"""Alpha158-inspired indicators restricted to the current 15 observed bars."""

import numpy as np
import torch

from .panel import FEATURE_NAMES


def rolling_features(close, high, low, volume, days):
    def blocks(values):
        return np.lib.stride_tricks.sliding_window_view(values, days, axis=0)

    def ratio(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=np.abs(b) > 1e-10)

    def corr(a, b):
        x = a - a.mean(-1, keepdims=True)
        y = b - b.mean(-1, keepdims=True)
        return ratio((x * y).sum(-1), np.sqrt((x * x).sum(-1) * (y * y).sum(-1)))

    prices = blocks(close)
    vol = blocks(volume)
    highest = blocks(high)
    lowest = blocks(low)
    last = prices[..., -1]
    peak = highest.max(-1)
    trough = lowest.min(-1)
    imax = highest.argmax(-1) + 1
    imin = lowest.argmin(-1) + 1
    time = np.arange(days) - (days - 1) / 2
    delta = np.diff(prices, axis=-1)
    change = np.diff(vol, axis=-1)
    returns = delta / prices[..., :-1]
    weighted = np.abs(returns) * vol[..., 1:]
    up = (delta > 0).mean(-1)
    down = (delta < 0).mean(-1)
    indicators = {
        "ROC": prices[..., 0] / last,
        "MA": prices.mean(-1) / last,
        "STD": prices.std(-1) / last,
        "BETA": (prices * time).sum(-1) / (time @ time) / last,
        "RSQR": corr(prices, time) ** 2,
        "RESI": (
            last - prices.mean(-1) - (prices * time).sum(-1) * time[-1] / (time @ time)
        )
        / last,
        "MAX": peak / last,
        "MIN": trough / last,
        "QTLU": np.quantile(prices, 0.8, axis=-1) / last,
        "QTLD": np.quantile(prices, 0.2, axis=-1) / last,
        "RANK": (prices <= last[..., None]).mean(-1),
        "RSV": ratio(last - trough, peak - trough),
        "IMAX": imax / days,
        "IMIN": imin / days,
        "IMXD": (imax - imin) / days,
        "CORR": corr(prices, np.log1p(vol)),
        "CORD": corr(returns, np.diff(np.log1p(vol), axis=-1)),
        "CNTP": up,
        "CNTN": down,
        "CNTD": up - down,
        "VMA": ratio(vol.mean(-1), vol[..., -1]),
        "VSTD": ratio(vol.std(-1), vol[..., -1]),
        "WVMA": ratio(weighted.std(-1), weighted.mean(-1)),
    }
    for prefix, diff in (("SUM", delta), ("VSUM", change)):
        total = np.abs(diff).sum(-1)
        indicators[prefix + "P"] = ratio(np.maximum(diff, 0).sum(-1), total)
        indicators[prefix + "N"] = ratio(np.maximum(-diff, 0).sum(-1), total)
        indicators[prefix + "D"] = ratio(diff.sum(-1), total)
    return indicators


def expand(panel):
    raw = panel.raw_windows.numpy()
    daily = np.concatenate((raw[0].transpose(1, 0, 2), raw[1:, :, -1])).astype(float)
    opening, high, low = np.exp(daily[..., 2:5]).transpose(2, 0, 1)
    spread = high - low
    upper = high - np.maximum(opening, 1)
    lower = np.minimum(opening, 1) - low
    shift = 2 - high - low
    features = {"KLEN": spread / opening}
    for name, value in (
        ("KMID", 1 - opening),
        ("KUP", upper),
        ("KLOW", lower),
        ("KSFT", shift),
    ):
        features[name] = value / opening
        features[name + "2"] = np.divide(
            value, spread, out=np.zeros_like(value), where=spread > 1e-10
        )

    volume = panel.volume.numpy()[:-1].astype(float)
    if not np.isfinite(volume).all() or (volume < 0).any():
        raise ValueError("Expected finite nonnegative vol")
    close = panel.close.numpy()[:-1]
    n_train = len(panel.split_indices["train"])
    windows = torch.empty((*raw.shape[:3], 6 + 9 + 3 * 29))
    windows[..., :6] = panel.windows
    windows[:, :, 0, :2] = 0  # first bar has no within-window predecessor
    names = list(FEATURE_NAMES)
    for days in (1, 5, 10, 15):
        if days > 1:
            features = rolling_features(close, high * close, low * close, volume, days)
        block = np.stack(list(features.values()), axis=-1)
        # Last training input ends at raw day n_train+13, inclusive.
        fit = block[: n_train + 15 - days].reshape(-1, len(features))
        q25, center, q75 = np.quantile(fit, [0.25, 0.5, 0.75], axis=0)
        scale = np.where(q75 - q25 > 1e-8, q75 - q25, 1)
        values = torch.from_numpy(
            np.clip((block - center) / scale, -8, 8).astype("float32")
        )
        dest = windows[..., len(names) : len(names) + len(features)]
        dest[:, :, : days - 1] = 0
        dest[:, :, days - 1 :] = values.unfold(0, 16 - days, 1).transpose(-1, -2)
        names.extend(f"{name}_{days}" for name in features)
        panel.feature_center.extend(center.tolist())
        panel.feature_scale.extend(scale.tolist())
    panel.windows = windows
    return names
