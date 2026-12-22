"""Independent, strict evaluation of an exported CSV against the course test prices."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def score(csv, root):
    pred = pd.read_csv(
        csv,
        dtype={"clean_ticker": str},
        parse_dates=["target_date"],
        float_precision="round_trip",
    )
    true = pd.read_csv(
        Path(root) / "test" / "prices.csv",
        dtype={"clean_ticker": str},
        parse_dates=["date"],
        usecols=["clean_ticker", "date", "close_return", "istrade"],
    ).rename(columns={"date": "target_date"})
    keys = ["target_date", "clean_ticker"]
    x = pred.set_index(keys, verify_integrity=True).sort_index()
    y = true.set_index(keys, verify_integrity=True).sort_index()
    if not x.index.equals(y.index):
        raise ValueError("Prediction and price keys differ.")
    p = x.predicted_log_return
    if not np.isfinite(p).all():
        raise ValueError("Predictions must be finite.")
    z = np.log1p(y.close_return)
    keep = y.istrade > 0
    mse = ((p[keep] - z[keep]) ** 2).mean()
    joined = pd.DataFrame({"p": p[keep], "y": z[keep]})
    r = []
    for _, g in joined.groupby(level="target_date"):
        r.append(np.corrcoef(rankdata(g.p), rankdata(g.y))[0, 1])
    return dict(
        rows=len(x),
        scored=int(keep.sum()),
        days=len(r),
        rank_ic=float(np.mean(r)),
        mse=float(mse),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("csv", type=Path)
    a.add_argument("--prices", type=Path, default=Path("hs300/splits"))
    args = a.parse_args()
    print(score(args.csv, args.prices))
