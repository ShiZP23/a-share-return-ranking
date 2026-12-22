"""Synthetic regression checks. No course data, fitted weights or forecasts."""

import unittest
import numpy as np
import pandas as pd
from evaluate import lab, reverse, N
from stocklab.limit_model import combine


class TransferTests(unittest.TestCase):
    def test_event_override_before_centering(self):
        baseline = np.array([[0.001, -0.003, 0.002]])
        state = np.array([[0, 1, 0]])
        pair = np.array([[[0.0, 0.0], [0.020, -0.008], [0.0, 0.0]]])
        expected = np.array([[0.001, 0.018, 0.002]])
        np.testing.assert_allclose(
            combine(baseline, state, pair), expected - expected.mean()
        )

    def test_as_of_close(self):
        rng = np.random.default_rng(42)
        n = 18 * N
        price = rng.uniform(8, 24, n)
        panel = pd.DataFrame(
            dict(
                date=np.repeat(pd.date_range("2020-01-01", periods=18), N),
                clean_ticker=np.tile(np.arange(N), 18),
                open=price * rng.uniform(0.98, 1.02, n),
                close=price,
                vwap=price * rng.uniform(0.98, 1.02, n),
                close_nr=price,
                vol=rng.uniform(10000, 500000, n),
                close_return=rng.normal(0, 0.035, n),
                high=price * 1.04,
                low=price * 0.96,
            )
        )[lab.PRICE]
        base = rng.normal(0, 0.001, (1, N))
        window = panel.iloc[N : 16 * N]
        s, h = lab.features(window)
        stats = {k: [-2.0, -1.0, 0.0, 1.0, 2.0] for k in h}
        expected = reverse(s, h, stats, np.array([14]), base)
        self.assertTrue(np.isfinite(expected).all())
        self.assertGreater(np.std(expected - base), 1e-8)
        # The same signal date in the long panel has an extra older bar and two future bars.
        actual = reverse(*lab.features(panel), stats, np.array([15]), base)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
