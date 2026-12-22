"""Rebuild the published fixed path, without rerunning the historical model search."""

import os, sys, json
from pathlib import Path
from types import SimpleNamespace

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="3", MKL_NUM_THREADS="3")
from paths_local import ROOT, HERE, LAB

sys.path.insert(0, str(ROOT / "experiments/sprint19"))
os.chdir(ROOT)
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import law19, run19, monitor, lab, filter16
from src.retrieval import calibrate_and_fuse_retrieval
from src.metrics import compute_daily_metrics

law19.W = Path("outputs/stocklab/weights")
RULE16 = "turnover__floor_vwap_750"
RULE19 = "independent__veto__300"
CALIBRATION = (0.95, 1.10, 0.002)
N = 308


def static(p, raw):
    a = np.load(HERE / "banks/static_42.npz")
    fit = a["fit"]
    expected = (
        (p.split == "train") & p.is_valid_target & (p.date >= p.date.unique()[14])
    )
    assert np.array_equal(fit, expected.to_numpy())
    signals = SimpleNamespace(ev_cs_gated=a["event"], vol_rel=a["vol"])
    return calibrate_and_fuse_retrieval(
        raw,
        signals,
        p.date.to_numpy(),
        fit,
        np.where(fit, p.target_log_ret.to_numpy(), 0.0),
        872,
        N,
        use_peer=False,
        use_event=True,
        use_vol_risk=True,
    ).reshape(-1, N)


def fusion(p, split, base):
    # Sprint 13 evaluation.assemble, restricted to the two branches used by F_mixed.
    x = pd.read_csv(
        HERE / f"aux_{split}.csv",
        dtype={"clean_ticker": str},
        float_precision="round_trip",
    )
    keys = p.loc[p.split == split, lab.KEY]
    assert np.array_equal(pd.to_datetime(x.date).to_numpy(), keys.date.to_numpy())
    assert np.array_equal(x.clean_ticker, keys.clean_ticker)

    def norm(a):
        x = np.asarray(a).reshape(-1, N)
        return (
            (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-10)
        ).clip(-5.0, 5.0)

    def av(keys):
        return norm(np.mean([norm(x[k]) for k in keys], axis=0))

    night = av(["split_gap", "robust_gap", "within_gap", "gap_dual"])
    defensive = av(["neutral_dual2", "within_style", "robust_style"])
    return base - 0.30 * base.clip(-0.0016, 0.0016) + 0.00008 * (night + defensive)


def reverse(S, H, stats, q, base):
    s, h = lab.subset(S, H, q)
    return dict(filter16.signals(s, h, stats, base, RULE16))[RULE16]


def forecast(p, split, S, H, stats, features, raw, anchor, partial):
    q = np.flatnonzero(p.split.iloc[::N].to_numpy() == split)
    df = p.loc[p.split == split].reset_index(drop=True)
    stages = dict(transformer=raw.reshape(-1, N)[q], event=anchor[q])
    if not partial:
        stages["fusion"] = fusion(p, split, anchor[q])
    base = stages["event" if partial else "fusion"]
    prior = reverse(S, H, stats, q, base)
    stages["reversal"] = prior
    inputs, factors = features
    history = law19.forecast(
        inputs, 3 if split == "val" else 4, np.arange(q[0] - 10, q[-1] + 1)
    )
    f, m = monitor.monitor(p[law19.FIELDS], factors, q, history)
    for label, ablate in [("sprint19", ""), ("no_fallback", "fallback")]:
        r, g = run19.predict_one(prior, f, m, RULE19, ablate)
        stages[label] = run19.calibrated(r, g, CALIBRATION)
        if not ablate:
            fallback = g[:, 0] == 0
            assert np.array_equal(stages[label][fallback], prior[fallback])
            print(split, "fallback days", fallback[:-1].sum())
    if split == "test" and not partial and LAB is not None and (LAB / "results/stack_audit.csv").is_file():
        extra_comparison(df, stages, S, H, stats, q)
    return df, stages, fallback


def extra_comparison(df, stages, S, H, stats, q):
    # Secondary, fixed comparisons. StockLab CSV dates are target dates.
    labdir = LAB
    saved = pd.read_csv(
        labdir / "results/stack_audit.csv",
        dtype={"clean_ticker": str},
        parse_dates=["target_date"],
        float_precision="round_trip",
    )
    assert np.array_equal(
        saved.target_date.to_numpy(), df.date.dt.tz_localize(None).to_numpy()
    )
    assert np.array_equal(saved.clean_ticker, df.clean_ticker)
    old = saved.predicted_log_return.to_numpy().reshape(-1, N)[1:]
    stages["stocklab"] = old
    stages["stocklab_s16"] = reverse(S, H, stats, q[:-1], old)
    from stocklab import io_panel as market_day, limit_model

    data, dates, names = market_day.read_bars(ROOT.parent / "splits", ["test"])
    assert np.array_equal(names, df.clean_ticker.iloc[:N])
    assert np.array_equal(dates, df.date.dt.tz_localize(None).iloc[::N].to_numpy())
    wide = np.array([k.startswith(("30", "68")) for k in names])
    event = limit_model.classify(data[:-1], wide) != 0
    for key in ["sprint19", "reversal"]:
        stages[key + "_stocklab_events"] = np.where(event, old, stages[key][:-1])


def score(df, stages, fallback, split, dest):
    dates = df.date.iloc[::N].reset_index(drop=True)
    close = df.close.to_numpy().reshape(-1, N)
    trade = df.istrade.to_numpy().reshape(-1, N) == 1
    truth = np.log(close[1:] / close[:-1])
    mask = trade[1:] & trade[:-1]
    if split == "test":
        assert mask.sum() == 56658 and len(mask) == 184
    assert np.array_equal(mask, df.is_valid_target.to_numpy().reshape(-1, N)[:-1])
    daily = pd.DataFrame(
        dict(
            signal_date=dates.iloc[:-1],
            target_date=dates.iloc[1:].to_numpy(),
            n=mask.sum(1),
            fallback=fallback[:-1],
        )
    )
    pred = df.iloc[:-N][lab.KEY].copy().rename(columns={"date": "signal_date"})
    pred["target_date"] = df.date.iloc[N:].to_numpy()
    rows = []
    for key, scores in stages.items():
        a = scores[: len(mask)]
        assert a.shape == truth.shape and np.isfinite(a).all()
        pred[key] = a.ravel()
        ic = np.array(
            [
                np.corrcoef(rankdata(x[ok]), rankdata(y[ok]))[0, 1]
                for x, y, ok in zip(a, truth, mask)
            ]
        )
        err = np.where(mask, (a - truth) ** 2, 0)
        daily[key + "_ic"] = ic
        daily[key + "_mse"] = err.sum(1) / mask.sum(1)
        rows.append(
            dict(
                split=split,
                model=key,
                days=len(ic),
                n=mask.sum(),
                rank_ic=ic.mean(),
                mse_x1e4=1e4 * err.sum() / mask.sum(),
                positive=(ic > 0).mean(),
            )
        )
        if key == "sprint19":
            labels = df.iloc[:-N].loc[mask.ravel(), ["date", "target_log_ret"]].copy()
            labels["pred"] = a[mask]
            verified, _ = compute_daily_metrics(
                labels.rename(columns={"target_log_ret": "target"})
            )
            np.testing.assert_allclose(
                [verified["mean_rank_ic"], verified["mse"]],
                [ic.mean(), err.sum() / mask.sum()],
                rtol=0,
                atol=1e-12,
            )
    daily.to_csv(dest / f"{split}_daily.csv", index=False)
    pred.to_parquet(dest / f"{split}_predictions.parquet", index=False)
    if split == "test":
        sub = pred[["clean_ticker", "target_date", "sprint19"]].copy()
        sub["target_date"] = sub.target_date.dt.tz_localize(None)
        sub.rename(columns={"sprint19": "predicted_log_return"}).to_csv(
            dest / "predictions.csv", index=False, float_format="%.17g"
        )
    return rows


def main(partial=False):
    dest = HERE / ("without_aux" if partial else "fixed")
    dest.mkdir(exist_ok=True)
    p = lab.panel(True)
    S, H = lab.features(p[lab.PRICE])
    stats = lab.fit_states(p, H)
    raw = np.load(HERE / "transformer.npy")
    anchor = static(p, raw)
    features = law19.features(p[law19.FIELDS])
    rows = []
    for split in ("val", "test"):
        df, stages, fallback = forecast(
            p, split, S, H, stats, features, raw, anchor, partial
        )
        rows += score(df, stages, fallback, split, dest)
    tab = pd.DataFrame(rows)
    tab.to_csv(dest / "scores.csv", index=False)
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.7f}"))


if __name__ == "__main__":
    main("--without-aux" in sys.argv)
