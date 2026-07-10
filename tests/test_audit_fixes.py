# -*- coding: utf-8 -*-
"""Tests for the cold_start sigma-cap and asymmetric calibrate_pi fixes. Run:
    python -m pytest tests/test_audit_fixes.py -v
"""
import unittest

import numpy as np
import pandas as pd

from src.cold_start import cold_start_forecast
from src.calibrate_pi import compute_scale_factors, apply_scale


class TestColdStartSigmaCap(unittest.TestCase):
    def _fixture(self):
        dates = pd.date_range("2024-01-01", periods=24, freq="MS")
        rows = []
        # established SKUs: ONE (brand x category x channel) group with a huge
        # spread of means (10 vs 1000) so the group std is inflated
        for uid, q in [("A||Ch", 10.0), ("B||Ch", 1000.0)]:
            for d in dates:
                rows.append(dict(unique_id=uid, ds=d, y=q, item_id=uid.split("||")[0], channel="Ch"))
        # NEW SKU: 2 recent observations (own signal), level 50
        for d in dates[-2:]:
            rows.append(dict(unique_id="N||Ch", ds=d, y=50.0, item_id="N", channel="Ch"))
        panel = pd.DataFrame(rows)
        static = pd.DataFrame([
            dict(unique_id="A||Ch", item_id="A", channel="Ch", brand="Br", category="Cat"),
            dict(unique_id="B||Ch", item_id="B", channel="Ch", brand="Br", category="Cat"),
            dict(unique_id="N||Ch", item_id="N", channel="Ch", brand="Br", category="Cat"),
        ])
        tiers = pd.DataFrame([
            dict(unique_id="A||Ch", tier="A"),
            dict(unique_id="B||Ch", tier="B"),
            dict(unique_id="N||Ch", tier="NEW"),
        ])
        return panel, static, tiers

    def test_pi_not_blown_by_group_std(self):
        panel, static, tiers = self._fixture()
        fc = cold_start_forecast(panel, static, tiers, horizon=6)
        n = fc[fc["unique_id"] == "N||Ch"].iloc[0]
        # without the cap: hi80 = 50 + 0.84*group_std(~700) ~= 640 -> hi80/pred ~= 12.8
        # with the cap (1.2*pred): hi80 <= 50 + 0.84*1.2*50 ~= 100 -> hi80/pred <= ~2
        self.assertGreater(n["pred_hi_80"], n["pred"], "hi80 must add a buffer above pred")
        self.assertLessEqual(n["pred_hi_80"], 2.1 * max(n["pred"], 1),
                             f"sigma inflated: hi80={n['pred_hi_80']:.0f} at pred={n['pred']:.0f}")
        self.assertLessEqual(n["pred_hi_95"], 3.0 * max(n["pred"], 1))


class TestCalibrateAsymmetric(unittest.TestCase):
    def _cv_rightskewed(self, n=300):
        rng = np.random.default_rng(0)
        y = rng.exponential(10.0, n)  # right-skewed demand
        return pd.DataFrame({
            "unique_id": ["S"] * n, "ds": range(n), "y": y,
            "ensemble": np.full(n, 10.0),
            "ensemble-lo-80": np.full(n, 5.0), "ensemble-hi-80": np.full(n, 15.0),
        })

    def test_returns_separate_k(self):
        cv = self._cv_rightskewed()
        classes = pd.DataFrame({"unique_id": ["S"], "class": ["smooth"]})
        sc = compute_scale_factors(cv, "ensemble", [80], classes)
        self.assertIn("k_hi", sc.columns)
        self.assertIn("k_lo", sc.columns)

    def test_upper_stretches_more_on_right_skew(self):
        cv = self._cv_rightskewed()
        classes = pd.DataFrame({"unique_id": ["S"], "class": ["smooth"]})
        sc = compute_scale_factors(cv, "ensemble", [80], classes)
        k_hi = sc["k_hi"].iloc[0]
        k_lo = sc["k_lo"].iloc[0]
        # right skew: the upper bound must stretch further than the lower one
        self.assertGreater(k_hi, abs(k_lo))

    def test_apply_preserves_monotonicity(self):
        cv = self._cv_rightskewed()
        classes = pd.DataFrame({"unique_id": ["S"], "class": ["smooth"]})
        sc = compute_scale_factors(cv, "ensemble", [80], classes)
        fc = pd.DataFrame({
            "unique_id": ["S"], "ds": [0], "ensemble": [10.0],
            "ensemble-lo-80": [5.0], "ensemble-hi-80": [15.0],
        })
        out = apply_scale(fc, sc, "ensemble", [80])
        self.assertLessEqual(out["ensemble-lo-80"].iloc[0], out["ensemble-hi-80"].iloc[0])
        self.assertGreaterEqual(out["ensemble-lo-80"].iloc[0], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
