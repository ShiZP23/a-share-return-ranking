"""Calendar-aligned inputs and exports for the course panel."""

from pathlib import Path
import numpy as np
import pandas as pd


def read_bars(root, parts):
    table = pd.concat(
        [
            pd.read_csv(
                Path(root) / s / "prices.csv",
                parse_dates=["date"],
                dtype={"clean_ticker": str},
            )
            for s in parts
        ]
    )
    table = table.sort_values(["date", "clean_ticker"])
    dates = pd.DatetimeIndex(table.date.unique())
    tickers = table.clean_ticker.unique().astype("U6")
    if not table.set_index(["date", "clean_ticker"]).index.equals(
        pd.MultiIndex.from_product([dates, tickers])
    ):
        raise ValueError("Expected one row for every date-stock pair.")

    def grid(name):
        return table[name].values.reshape(len(dates), len(tickers))

    c = grid("close")
    bars = np.stack(
        [np.log1p(grid("close_return")), np.log1p(grid("vwap_return"))]
        + [np.log(grid(k) / c) for k in ["open", "high", "low", "vwap"]]
        + [
            np.log1p(grid("vol") * grid("vwap")),
            np.log(grid("close_nr")),
            grid("istrade"),
        ],
        axis=-1,
    ).astype("f")
    if not np.isfinite(bars).all():
        raise ValueError("Nonfinite prices.")
    return bars, dates.to_numpy(), tickers


def load(file):
    with np.load(file, allow_pickle=False) as data:
        return dict(data)


def export(pred, ticker, dates, out):
    frame = pd.DataFrame(
        dict(
            clean_ticker=np.tile(ticker, len(dates)),
            target_date=np.repeat(dates, len(ticker)),
            predicted_log_return=pred.ravel(),
        )
    )
    frame.to_csv(out, index=False, float_format="%.17g")
