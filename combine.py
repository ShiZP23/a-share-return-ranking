"""Verify the Sprint 16 transfer under both scoring protocols."""

from evaluate import HERE, ROOT, N, lab, reverse, sys, np, pd, rankdata
from paths_local import LAB

if LAB is None:
    raise SystemExit("Set STOCKLAB_DIR to the private StockLab directory.")
from stocklab import io_panel as dm, verify_submission
from stocklab.events import correct_events
from stocklab.rebuild import from_checkpoint
from pathlib import Path
import argparse

SPLITS = ROOT.parent / "splits"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=Path, help="Rebuild from MASTER and refit the event models"
    )
    args = parser.parse_args()
    p = lab.panel(True)
    S, H = lab.features(p[lab.PRICE])
    stats = lab.fit_states(p, H)
    bars, dates, names = dm.read_bars(SPLITS, ["train", "val", "test"])
    assert np.array_equal(dates, p.date.iloc[::N].dt.tz_localize(None).to_numpy())
    assert np.array_equal(names, p.clean_ticker.iloc[:N].to_numpy())
    wide = np.array([k.startswith(("30", "68")) for k in names])
    if args.checkpoint:
        main_pred = from_checkpoint(bars, wide, SPLITS, LAB / "model", args.checkpoint)
    else:
        a = dm.load(LAB / "replay/anchor.npz")
        assert np.array_equal(a["ticker"], names) and np.array_equal(
            a["date"], dates[609:]
        )
        main_pred = a["fixed"] + correct_events(
            bars[594:-1], wide, dm.load(LAB / "replay/round.npz")
        )
    dest = HERE / ("rebuilt" if args.checkpoint else "fixed")
    dest.mkdir(exist_ok=True)
    q = np.arange(608, 871)
    hybrid = reverse(S, H, stats, q, main_pred)
    old_file = LAB / "results/stack_audit.csv"
    if old_file.exists():
        old = pd.read_csv(
            old_file,
            dtype={"clean_ticker": str},
            parse_dates=["target_date"],
            float_precision="round_trip",
        )
        assert old.set_index(["target_date", "clean_ticker"]).index.equals(
            pd.MultiIndex.from_product([dates[-185:], names])
        )
        stack = old.predicted_log_return.to_numpy().reshape(-1, N)
        combined = reverse(S, H, stats, q[-185:], stack)
    for i, t in enumerate(q):
        window = p.iloc[(t - 14) * N : (t + 1) * N]
        s, h = lab.features(window[lab.PRICE])
        one = reverse(s, h, stats, np.array([14]), main_pred[i : i + 1])
        np.testing.assert_allclose(one[0], hybrid[i], rtol=0, atol=1e-10)
        if i >= 78 and old_file.exists():
            j = i - 78
            one = reverse(s, h, stats, np.array([14]), stack[j : j + 1])
            np.testing.assert_allclose(one[0], combined[j], rtol=0, atol=1e-10)
    rows = []
    for split, start, end in [("val", 609, 687), ("test", 687, 872)]:
        df = p.iloc[start * N : end * N]
        y = np.log1p(df.close_return.to_numpy().reshape(-1, N))
        trade = df.istrade.to_numpy().reshape(-1, N) == 1
        scores = {
            "main": main_pred[start - 609 : end - 609],
            "main_s16": hybrid[start - 609 : end - 609],
        }
        if split == "test" and old_file.exists():
            scores.update(stack=stack, stack_s16=combined)
        for key, x in scores.items():
            if split == "test" and key.endswith("_s16"):
                path = dest / f"{key}_185.csv"
                dm.export(x, names, dates[-185:], path)
                print(key, verify_submission.score(path, SPLITS))
            for mode in ["stocklab", "sprint"]:
                if mode == "sprint":
                    mask = trade[1:] & trade[:-1]
                    pred = x[1:]
                    c = df.close.to_numpy().reshape(-1, N)
                    truth = np.log(c[1:] / c[:-1])
                else:
                    pred, truth, mask = x, y, trade
                ic = np.array(
                    [
                        np.corrcoef(rankdata(a[m]), rankdata(b[m]))[0, 1]
                        for a, b, m in zip(pred, truth, mask)
                    ]
                )
                rows.append(
                    dict(
                        split=split,
                        protocol=mode,
                        model=key,
                        days=len(ic),
                        n=mask.sum(),
                        ic=ic.mean(),
                        mse_x1e4=((pred[mask] - truth[mask]) ** 2).mean() * 1e4,
                    )
                )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(dest / "transfer.csv", index=False)
    if not (dest / "test_daily.csv").exists():
        return
    d = pd.read_csv(dest / "test_daily.csv")
    if "stocklab_s16_ic" not in d:
        return
    d["gain"] = d.stocklab_s16_ic - d.stocklab_ic
    monthly = d.groupby(d.signal_date.str[:7])[
        ["stocklab_ic", "stocklab_s16_ic", "gain", "sprint19_ic"]
    ].mean()
    print(monthly)
    monthly.to_csv(dest / "monthly.csv")


if __name__ == "__main__":
    main()
