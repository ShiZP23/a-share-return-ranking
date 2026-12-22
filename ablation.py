"""Paired, retrospective ablations of the fixed StockLab + Sprint 16 pipeline."""

import argparse
from pathlib import Path
import json
from threadpoolctl import threadpool_limits
from evaluate import ROOT, HERE, LAB, N, lab, reverse, np, pd, rankdata
from stocklab import io_panel, limit_model as lm, short_lookup as sl, peer
from stocklab.events import correct_events
from stocklab.rebuild import master


def main(checkpoint):
    if LAB is None:
        raise SystemExit('Set STOCKLAB_DIR to the StockLab handoff directory.')
    p = lab.panel(True)
    splits = ROOT.parent / "splits"
    bars, dates, names = io_panel.read_bars(splits, ["train", "val", "test"])
    assert np.array_equal(dates, p.date.iloc[::N].dt.tz_localize(None).to_numpy())
    assert np.array_equal(names, p.clean_ticker.iloc[:N])
    S, H = lab.features(p[lab.PRICE])
    stats = lab.fit_states(p, H)
    q = np.arange(608, 871)

    def adjust(x):
        return reverse(S, H, stats, q, x)

    wide = np.array([k.startswith(("30", "68")) for k in names])
    obs = bars[:-1]
    train = np.where(obs[15:609, :, 8] > 0, obs[15:609, :, 0], np.nan).astype(float)
    raw = master(splits, checkpoint)
    bank = io_panel.load(LAB / "replay/round.npz")
    cache = io_panel.load(LAB / "replay/anchor.npz")
    assert np.array_equal(cache["date"], dates[609:]) and np.array_equal(
        cache["ticker"], names
    )
    params = io_panel.load(LAB / "model/features.npz")
    mask = lm.classify(obs, wide)[q] != 0
    change = correct_events(obs[594:], wide, bank)
    old = bank["old_event"].clip(-0.115, 0.115)
    model = peer.order(obs, train, LAB / "model", raw)
    signals = [lm.unit(model), lm.unit(model - peer.z(raw)), lm.unit(peer.z(raw))]
    corrections = [np.zeros_like(old) for _ in signals]
    px = obs[:, :, [0, 2, 3, 4, 5, 6, 7, 8]]
    for j, t in enumerate(q):
        k, y, _ = sl.cases(px[t - 14 : t + 1])
        x = sl.lookup(sl.neighborhood(k), y)
        for b, c in zip(signals, corrections):
            c[j] = sl.adjust(sl.contributions(x, b[j], mask[j], params), mask[j])

    def mix(i):
        return lm.demean(np.where(mask, old, 0.00058 * signals[i])) + corrections[i]

    # Use one rebuilt base throughout. Near-ties can change short-window ranks.
    fixed = mix(0)
    diff = np.abs(fixed - cache["fixed"])
    print(
        "Reconstruction |delta|, max and rows > 1e-7:", diff.max(), (diff > 1e-7).sum()
    )
    assert diff.max() < 5e-7 and (diff > 1e-7).sum() < 10
    base = fixed + change
    full = adjust(base)
    all_regular = lm.demean(0.00058 * signals[0]) + corrections[0]
    forecasts = dict(
        full=full,
        no_master=adjust(mix(1) + change),
        no_peer_activity=adjust(mix(2) + change),
        no_event=adjust(all_regular),
        no_error_lookup=adjust(fixed),
        no_short=adjust(base - corrections[0]),
        no_reversal=base,
        always_reverse=base + 0.00075 * lab.subset(S, H, q)[0]["vwap"],
        master_only=0.00058 * lm.unit(raw),
    )
    out = {}
    rng = np.random.default_rng(42)
    for split, ix in [("val", slice(1, 78)), ("test", slice(79, None))]:
        r = p[p.split == split]
        c = r.close.to_numpy().reshape(-1, N)
        y = np.log(c[1:] / c[:-1])
        tr = r.istrade.to_numpy().reshape(-1, N) == 1
        ok = tr[1:] & tr[:-1]
        n = ok.sum(1)
        assert len(y) == (77 if split == "val" else 184)

        def rank(v):
            a = rankdata(np.where(ok, v, np.nan), axis=1, nan_policy="omit")
            return np.nan_to_num(
                (a - np.nanmean(a, 1, keepdims=True)) / np.nanstd(a, 1, keepdims=True)
            )

        target = rank(y)
        b = (
            rng.integers(len(n), size=(10000, (len(n) + 14) // 15, 1)) + np.arange(15)
        ) % len(n)
        b = b.reshape(len(b), -1)[:, : len(n)]
        results = {}
        daily = {}
        for name, v in forecasts.items():
            pred = v[ix]
            ic = (rank(pred) * target).sum(1) / n
            err = np.where(ok, (pred - y) ** 2, 0).sum(1) * 1e4
            daily[name] = ic
            if name == "full":
                ref, loss = ic, err
            delta = ref - ic
            gain = err - loss
            results[name] = dict(
                ic=ic.mean(),
                mse_x1e4=err.sum() / n.sum(),
                ic_diff=delta.mean(),
                ic_ci=np.quantile(delta[b].mean(1), [0.025, 0.975]).tolist(),
                mse_gain_ci=np.quantile(
                    gain[b].sum(1) / n[b].sum(1), [0.025, 0.975]
                ).tolist(),
            )
            print(
                split,
                name,
                round(ic.mean(), 7),
                round(err.sum() / n.sum(), 7),
                flush=True,
            )
        month = r.date.iloc[::N].iloc[:-1].dt.strftime("%Y-%m").to_numpy()
        monthly = pd.DataFrame(daily).groupby(month).mean()
        out[split] = dict(
            results=results,
            monthly=monthly.to_dict(orient="index"),
            days=len(n),
            count=int(n.sum()),
            events=int((mask[ix] & ok).sum()),
            reversal_days=int(((full - base)[ix].std(1) > 1e-12).sum()),
        )
    assert abs(out["test"]["results"]["full"]["ic"] - 0.09246923874062028) < 1e-6
    (HERE / "ablation.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    with threadpool_limits(1, user_api="blas"):
        main(parser.parse_args().checkpoint)
