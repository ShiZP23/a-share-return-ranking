"""Checks for the final two-stage forecast using only synthetic inputs."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments" / "sprint19")]
from research.models_nn import TemporalTransformerCrossStock
from monitor import law
from run19 import calibrated
from safety19 import brakes


class FinalModelTests(unittest.TestCase):
    @torch.no_grad()
    def test_stock_reordering_preserves_predictions(self):
        torch.manual_seed(42)
        model = TemporalTransformerCrossStock(11, market_gate=True).eval()
        x = torch.randn(1, 12, 15, 11)
        order = torch.randperm(12)
        expected = model(x)
        self.assertEqual(expected.shape, (1, 12))
        torch.testing.assert_close(model(x[:, order]), expected[:, order])

    def test_distribution_keeps_flat_mass_and_normalizes_excess(self):
        raw = {k: np.array([[0.2, 0.5, 0.8]]) for k in
               ("ord", "ret", "q10", "q25", "q50", "q75", "q90")}
        raw.update(up=np.array([[.55, .8, 0.]]), down=np.array([[.40, .4, 0.]]),
                   pos=np.full((1, 3), .012), neg=np.full((1, 3), .015))
        np.testing.assert_allclose(law(raw)["ev"], [[.0006, .003, 0.]])

    def test_short_or_long_failure_triggers_fallback(self):
        history = np.zeros((3, 4, 10))
        history[1, 1, -4:] = -.1
        history[2, 1, :6] = -.1
        names = ("low", "range", "quality", "lag", "rev", "dry",
                 "cdf", "tails", "prob", "pay")
        gates = brakes({"spread": np.full((3, 1), .018)},
                       {key: history.copy() for key in names})
        np.testing.assert_array_equal(gates["veto"].ravel(), [1, 0, 0])

    def test_calibration_monotone_and_fallback_exact(self):
        x = np.tile([-.006, -.002, -.001, 0., .001, .002, .006], (2, 1))
        y = calibrated(x, np.array([[1.], [0.]]), (.95, 1.10, .002))
        self.assertTrue(np.all(np.diff(y[0]) > 0))
        np.testing.assert_allclose(y[0, -2:], [.0019, .0063])
        np.testing.assert_array_equal(y[1], x[1])
