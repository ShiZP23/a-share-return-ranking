"""Construct 15-day sequences, fitting normalization on training prices."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch

SPLITS = ("train", "val", "test")
FEATURE_NAMES = (
    "close_return",
    "vwap_return",
    "open_to_close",
    "high_to_close",
    "low_to_close",
    "vwap_to_close",
)


@dataclass
class Panel:
    windows: torch.Tensor
    target: torch.Tensor
    traded: torch.Tensor
    dates: pd.DatetimeIndex
    tickers: list[str]
    split_indices: dict[str, torch.Tensor]
    feature_center: list[float]
    feature_scale: list[float]
    target_scale: float
    raw_windows: torch.Tensor
    volume: torch.Tensor | None = None
    close: torch.Tensor | None = None


def load_panel(
    root: Path,
    lookback: int,
    *,
    fit_days: int | None = None,
    include_test: bool = True,
    include_bars: bool = False
) -> Panel:
    price_columns = ["open", "high", "low", "close", "vwap"]
    columns = [
        "date",
        "clean_ticker",
        *price_columns,
        "close_return",
        "vwap_return",
        "istrade",
    ]
    splits = SPLITS if include_test else SPLITS[:2]
    if include_bars:
        columns.append("vol")
    frames = {
        split: pd.read_csv(
            root / split / "prices.csv",
            usecols=columns,
            dtype={"clean_ticker": str},
            parse_dates=["date"],
        )
        for split in splits
    }
    if any(frame.empty for frame in frames.values()):
        raise ValueError("Each split must contain price rows.")
    split_dates = {
        split: pd.DatetimeIndex(sorted(frame["date"].unique()))
        for split, frame in frames.items()
    }
    if any(split_dates[a][-1] >= split_dates[b][0] for a, b in zip(splits, splits[1:])):
        raise ValueError(
            "Train, validation, and test dates must be chronological and disjoint."
        )
    n_train = len(split_dates["train"]) if fit_days is None else fit_days
    if not lookback < n_train <= len(split_dates["train"]):
        raise ValueError(
            "Training needs dates for both the lookback and at least one subsequent label."
        )

    prices = (
        pd.concat(frames.values(), ignore_index=True)
        .set_index(["date", "clean_ticker"])
        .sort_index()
    )
    dates = pd.DatetimeIndex(prices.index.get_level_values("date").unique())
    tickers = sorted(prices.index.get_level_values("clean_ticker").unique())
    expected = pd.MultiIndex.from_product([dates, tickers], names=prices.index.names)
    if len(tickers) < 2 or not prices.index.equals(expected):
        raise ValueError(
            "StockMixer requires one row per date and ticker in a fixed stock universe."
        )

    raw = prices[price_columns].to_numpy(dtype=np.float64)
    returns = prices[["close_return", "vwap_return"]].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all() or (raw <= 0).any():
        raise ValueError("Price features must be finite and strictly positive.")
    if not np.isfinite(returns).all() or (returns <= -1).any():
        raise ValueError("Returns must be finite and greater than -1 for log1p.")

    log_prices = np.log(raw)
    log_returns = np.log1p(returns)
    price_ratios = log_prices[:, [0, 1, 2, 4]] - log_prices[:, [3]]
    features = np.column_stack((log_returns, price_ratios)).reshape(
        len(dates), len(tickers), -1
    )
    # Fit transforms using only observations that can appear in a training history.
    training_features = features[: n_train - 1].reshape(-1, len(FEATURE_NAMES))
    q25, center, q75 = np.quantile(training_features, [0.25, 0.50, 0.75], axis=0)
    scale = np.where(q75 > q25, q75 - q25, 1.0)
    normalized = np.clip((features - center) / scale, -8, 8).astype(np.float32)
    # The window ending on t-1 is aligned with the return recorded on t.
    windows = torch.from_numpy(normalized).unfold(0, lookback, 1)[:-1].transpose(-1, -2)
    raw_windows = (
        torch.from_numpy(features.astype(np.float32))
        .unfold(0, lookback, 1)[:-1]
        .transpose(-1, -2)
    )

    target = log_returns[:, 0].reshape(len(dates), len(tickers))[lookback:]
    traded = (
        prices["istrade"].eq(1).to_numpy().reshape(len(dates), len(tickers))[lookback:]
    )
    train_traded = traded[: n_train - lookback]
    if not train_traded.any():
        raise ValueError("No traded targets in training.")
    target_scale = float(target[: n_train - lookback][train_traded].std())
    if target_scale <= 0:
        raise ValueError("Training targets must have variation.")

    target_dates = dates[lookback:]
    indices = {
        split: torch.from_numpy(np.flatnonzero(target_dates.isin(split_dates[split])))
        for split in splits
    }
    return Panel(
        windows,
        torch.tensor(target, dtype=torch.float64),
        torch.from_numpy(traded.copy()),
        target_dates,
        tickers,
        indices,
        center.tolist(),
        scale.tolist(),
        target_scale,
        raw_windows,
        (
            torch.from_numpy(
                prices["vol"].to_numpy(copy=True).reshape(len(dates), len(tickers))
            )
            if include_bars
            else None
        ),
        (
            torch.from_numpy(raw[:, 3].copy().reshape(len(dates), len(tickers)))
            if include_bars
            else None
        ),
    )
