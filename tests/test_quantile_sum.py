# -*- coding: utf-8 -*-
"""Tests for the quantile-of-sum ordering fix. Run:
    python -m pytest tests/test_quantile_sum.py -v
"""
import unittest

import numpy as np
import pandas as pd

from src.quantile_sum import _inv_cdf, quantile_of_sum, recommend_order_qsum


# monthly anchor points in A/B-tier semantics: median=p50, hi80=p90, hi95=p97.5
def _month(median, hi80, hi95):
    return (np.array([0.5, 0.90, 0.975]), np.array([median, hi80, hi95], float))


class TestInvCdf(unittest.TestCase):
    def test_monotone_in_u(self):
        p, v = _month(10, 20, 30)
        u = np.linspace(0.01, 0.99, 50)
        out = _inv_cdf(p, v, u)
        self.assertTrue(np.all(np.diff(out) >= -1e-9), "Q(u) must be non-decreasing")

    def test_hits_known_points(self):
        p, v = _month(10, 20, 30)
        got = _inv_cdf(p, v, np.array([0.5, 0.90, 0.975]))
        np.testing.assert_allclose(got, [10, 20, 30], rtol=1e-6)

    def test_nonnegative(self):
        p, v = _month(0, 0, 5)
        out = _inv_cdf(p, v, np.linspace(0.001, 0.999, 100))
        self.assertTrue(np.all(out >= 0))


class TestQuantileOfSum(unittest.TestCase):
    def test_comonotonic_recovers_sum_of_quantiles(self):
        # rho -> 1: months move together => q(sum) = sum of q. Reproduces legacy behavior.
        months = [_month(10, 20, 30)] * 6
        sum_of_q = 6 * 20  # sum of monthly p90
        res = quantile_of_sum(months, target=0.90, rho=0.999, n_samples=40000, seed=0)
        self.assertAlmostEqual(res, sum_of_q, delta=sum_of_q * 0.05)

    def test_independence_shrinks_upper_quantile(self):
        # rho = 0: diversification => q(sum) strictly between sum of medians and sum of q.
        months = [_month(10, 20, 30)] * 6
        res = quantile_of_sum(months, target=0.90, rho=0.0, n_samples=40000, seed=0)
        self.assertGreater(res, 6 * 10)   # above sum of medians
        self.assertLess(res, 6 * 20)      # below sum of p90 (less over-ordering)

    def test_intermittent_no_collapse(self):
        # Core of the fix. A C-tier month: p50=0, p80=0, p95=5. Sum of monthly p80 = 0,
        # but the true q80 of the 6-month sum is positive (audit: collapse-to-zero).
        m = (np.array([0.5, 0.80, 0.95]), np.array([0.0, 0.0, 5.0]))
        months = [m] * 6
        sum_of_q80 = 6 * 0.0  # legacy behavior = 0 -> stockout
        res = quantile_of_sum(months, target=0.80, rho=0.5, n_samples=40000, seed=0)
        self.assertEqual(sum_of_q80, 0.0)
        self.assertGreater(res, 0.0, "quantile of the sum must not collapse to zero")

    def test_deterministic(self):
        months = [_month(10, 20, 30)] * 6
        a = quantile_of_sum(months, 0.90, rho=0.5, n_samples=20000, seed=0)
        b = quantile_of_sum(months, 0.90, rho=0.5, n_samples=20000, seed=0)
        self.assertEqual(a, b)

    def test_single_month(self):
        res = quantile_of_sum([_month(10, 20, 30)], target=0.90, seed=0)
        self.assertAlmostEqual(res, 20, delta=0.5)

    def test_monotone_in_rho(self):
        # the upper quantile of the sum grows with correlation (more co-movement -> fatter tail)
        months = [_month(10, 20, 30)] * 6
        lows = quantile_of_sum(months, 0.90, rho=0.1, n_samples=40000, seed=1)
        highs = quantile_of_sum(months, 0.90, rho=0.9, n_samples=40000, seed=1)
        self.assertLess(lows, highs)


class TestRecommendOrderQsum(unittest.TestCase):
    def _fc(self):
        rows = []
        for uid, tier, base in [("S_A", "A", 100.0), ("S_C", "C", 0.0)]:
            for k in range(6):
                ds = pd.Timestamp("2025-06-01") + pd.DateOffset(months=k)
                if tier == "A":
                    rows.append(dict(unique_id=uid, ds=ds, pred=base, pred_lo_80=base*0.6,
                                     pred_hi_80=base*1.5, pred_lo_95=base*0.4, pred_hi_95=base*2.0))
                else:  # intermittent C: median 0, p80 0, p95 5
                    rows.append(dict(unique_id=uid, ds=ds, pred=0.0, pred_lo_80=0.0,
                                     pred_hi_80=0.0, pred_lo_95=0.0, pred_hi_95=5.0))
        return pd.DataFrame(rows)

    def test_returns_positive_and_no_collapse(self):
        fc = self._fc()
        tier_map = {"S_A": "A", "S_C": "C"}
        orders = recommend_order_qsum(fc, tier_map, rho=0.5, n_samples=20000, seed=0)
        self.assertIn("S_A", orders.index)
        self.assertIn("S_C", orders.index)
        # C-tier SKU: legacy sum of pred_hi_80 = 0, new value > 0
        self.assertGreater(orders["S_C"], 0.0)
        # A-tier SKU: q90 of the sum at rho=0.5 is below sum of pred_hi_80 (6*150=900)
        # and above sum of medians (600)
        self.assertLess(orders["S_A"], 900)
        self.assertGreater(orders["S_A"], 600)


if __name__ == "__main__":
    unittest.main(verbosity=2)
