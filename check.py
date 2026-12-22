"""Verify the frozen weights, time boundaries and on-disk predictions."""

from evaluate import (
    HERE,
    ROOT,
    N,
    law19,
    lab,
    monitor,
    reverse,
    RULE19,
    run19,
    pd,
    np,
    rankdata,
    sys,
    json,
)


def windows():
    p = lab.panel(True)
    S, H = lab.features(p[lab.PRICE])
    stats = lab.fit_states(p, H)
    x, f = law19.features(p[law19.FIELDS])
    seed = np.load(HERE / "seed_42/pred.npy").reshape(-1, N)
    for split, fold in [("val", 3), ("test", 4)]:
        q = np.flatnonzero(p.split.iloc[::N].to_numpy() == split)
        raw = law19.forecast(x, fold, np.arange(q[0] - 10, q[-1] + 1))
        full, mem = monitor.monitor(p[law19.FIELDS], f, q, raw)
        rev = reverse(S, H, stats, q, seed[q])
        for i, t in enumerate(q):
            small = p.iloc[(t - 14) * N : (t + 1) * N]
            sx, sf = law19.features(small[law19.FIELDS])
            np.testing.assert_allclose(sx[4:], x[t - 10 : t + 1], rtol=0, atol=1e-7)
            sq = np.array([14])
            one, hist = monitor.monitor(
                small[law19.FIELDS], sf, sq, {k: v[i : i + 11] for k, v in raw.items()}
            )
            for a, b in [(one, full), (hist, mem)]:
                for k, v in a.items():
                    np.testing.assert_allclose(v[0], b[k][i], atol=1e-9, rtol=0)
            s, h = lab.features(small[lab.PRICE])
            check = reverse(s, h, stats, sq, seed[t : t + 1])
            np.testing.assert_allclose(check[0], rev[i], rtol=0, atol=1e-10)
        _, g = run19.predict_one(rev, full, mem, RULE19)
        print(
            split,
            len(q),
            "independent 15-day windows verified, fallback",
            int((g[:-1, 0] == 0).sum()),
        )


def weights():
    import torch
    import research.runner as runner
    from src.features import PRICE_DAILY_COLS as cols

    torch.set_num_threads(4)
    cache = runner.SharedDatasetCache()
    np.testing.assert_array_equal(
        cache.df[cols].to_numpy(dtype="f"), np.load(HERE / "price_inputs.npy")
    )
    td = cache.get_sequence_tensor("price")
    spec = json.loads((HERE / "spec.json").read_text())
    assert td["seq_cols"] == cols and len(cols) == 11
    for seed in spec["seeds"]:
        dest = HERE / f"seed_{seed}"
        m = runner.build_nn_model(spec["params"]["arch"], 11, 15, spec["params"])
        m.load_state_dict(
            torch.load(dest / "best.pt", map_location="cpu", weights_only=True)
        )
        with torch.no_grad():
            u = runner._predict_nn_full(m, td, torch.device("cpu"), 32)
        c = json.loads((dest / "calibration.json").read_text())
        v = c["a"] * u + c["b"]
        err = np.max(abs(v - np.load(dest / "pred.npy")))
        print("Reloaded", seed, "max abs difference", err)
        assert err < 1e-7


def predictions():
    out = HERE / "fixed"
    df = pd.read_csv(
        out / "predictions.csv",
        dtype={"clean_ticker": str},
        parse_dates=["target_date"],
        float_precision="round_trip",
    )
    p = pd.read_csv(
        ROOT.parent / "splits/test/prices.csv",
        dtype={"clean_ticker": str},
        parse_dates=["date"],
    ).sort_values(["date", "clean_ticker"])
    assert df.set_index(["target_date", "clean_ticker"]).index.equals(
        p.iloc[N:].set_index(["date", "clean_ticker"]).index
    )
    u = df.predicted_log_return.to_numpy().reshape(-1, N)
    ok = p.istrade.to_numpy().reshape(-1, N) == 1
    ok = ok[:-1] & ok[1:]
    y = np.diff(np.log(p.close.to_numpy().reshape(-1, N)), axis=0)
    close = p.close.to_numpy().reshape(-1, N)
    # Preserve exact zero/equal-return ties as specified by audit19.py.
    target = np.log(close[1:] / close[:-1])
    np.testing.assert_allclose(y, target, atol=1e-13)
    ic = np.mean(
        [
            np.corrcoef(rankdata(a[m]), rankdata(b[m]))[0, 1]
            for a, b, m in zip(u, target, ok)
        ]
    )
    mse = ((u[ok] - y[ok]) ** 2).mean()
    tab = (
        pd.read_csv(out / "scores.csv")
        .query("split=='test' and model=='sprint19'")
        .iloc[0]
    )
    np.testing.assert_allclose(
        [ic, mse], [tab.rank_ic, tab.mse_x1e4 / 1e4], rtol=0, atol=1e-12
    )
    print("Predictions", len(df), ok.sum(), "scored", ic, mse)
    daily = pd.read_csv(out / "test_daily.csv")
    idx = (
        np.random.default_rng(42).integers(184, size=(10000, 13, 1)) + np.arange(15)
    ) % 184
    idx = idx.reshape(10000, -1)[:, :184]
    rows = []
    for k, j in [
        ("event", "transformer"),
        ("fusion", "event"),
        ("reversal", "fusion"),
        ("sprint19", "reversal"),
        ("sprint19", "no_fallback"),
        ("sprint19", "stocklab"),
        ("stocklab_s16", "stocklab"),
        ("sprint19_stocklab_events", "sprint19"),
    ]:
        if k + "_ic" not in daily or j + "_ic" not in daily:
            continue
        di = (daily[k + "_ic"] - daily[j + "_ic"]).to_numpy()
        n = daily.n.to_numpy()
        gain = (daily[j + "_mse"] - daily[k + "_mse"]).to_numpy() * 1e4 * n
        l, h = np.quantile(di[idx].mean(1), [0.025, 0.975])
        a, b = np.quantile(gain[idx].sum(1) / n[idx].sum(1), [0.025, 0.975])
        rows.append(
            dict(
                model=k,
                ref=j,
                delta_ic=di.mean(),
                low=l,
                high=h,
                mse_gain_x1e4=gain.sum() / n.sum(),
                gain_low=a,
                gain_high=b,
            )
        )
    pd.DataFrame(rows).to_csv(out / "paired.csv", index=False)


if __name__ == "__main__":
    for task in sys.argv[1:] or ["windows", "weights", "predictions"]:
        {"windows": windows, "weights": weights, "predictions": predictions}[task]()
