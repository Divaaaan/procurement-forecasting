"""Quantile of summed demand over the lead period (fix A from the methodology audit).

Problem. `recommend.build_recommendation` ordered `Sum_m q(demand_m)` - the sum of
per-month upper quantiles. For procurement over lead L the correct quantity is
`q(Sum_m demand_m)`, the quantile of TOTAL demand over L months. Equality holds only
under perfect positive correlation across months (comonotonic); otherwise
`Sum_m q(demand_m)` is systematically biased:
  * smooth/correlated demand -> over-order (buffer inflated);
  * intermittent (>20% zero months) -> per-month q80 = 0, sum of zeros = 0,
    while the true q80 of the sum is positive -> UNDER-order -> stockout.

Method. For each of the L months we reconstruct the quantile function Q_m(u) from
known points (median + upper quantiles; their percentiles depend on the tier -
see fix B). We sample months with equicorrelation `rho` via a Gaussian copula,
sum the draws, and take the `target` quantile of the sum. Deterministic (fixed seed).

Limiting checks (see tests/test_quantile_sum.py):
  * rho->1 (comonotonic) => q(Sum) -> Sum q  (reproduces the old behavior);
  * rho<1, smooth => q(Sum) < Sum q (less over-order);
  * intermittent with zero per-month q80 but positive q95 => q(Sum) > 0
    (fixes the collapse-to-zero - the core of the fix).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from scipy.special import ndtr as _norm_cdf  # standard normal CDF, vectorized
except Exception:  # pragma: no cover - scipy ships with StatsForecast; fallback just in case
    from math import erf
    def _norm_cdf(x):
        x = np.asarray(x, float)
        return 0.5 * (1.0 + np.vectorize(erf)(x / np.sqrt(2.0)))


# What pred_hi_80 / pred_hi_95 ACTUALLY hold per tier (confirmed by audit B):
#   A/B - Nixtla level=80/95 two-sided -> upper = p90 / p97.5
#   C/NEW - honest empirical/normal p80 / p95
TIER_UPPER_PCT: dict[str, tuple[float, float]] = {
    "A": (0.90, 0.975), "B": (0.90, 0.975),
    "C": (0.80, 0.95), "NEW": (0.80, 0.95),
}

# Target service level of the SUM quantile per tier. Default = the tier's current
# effective level, so fix A changes only Sum q -> q(Sum) in isolation. Moving these
# levels to a single value is a separate business decision (fix B).
TIER_TARGET: dict[str, float] = {"A": 0.90, "B": 0.90, "C": 0.80, "NEW": 0.80}

# Lower percentiles for A/B (their pred_lo_80=p10, pred_lo_95=p2.5); C/NEW: lo=0.
TIER_LOWER_PCT: dict[str, tuple[float, float]] = {
    "A": (0.10, 0.025), "B": (0.10, 0.025),
}


def _inv_cdf(percentiles: np.ndarray, values: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Quantile function Q(u) from reference points (percentile -> value).

    Inside the range - monotone linear interpolation. Right tail (u above the
    highest point) - exponential (linear in t=-log(1-u), respects right-skew).
    Left tail - linear to zero. Result is clipped to >=0.
    """
    p = np.asarray(percentiles, float)
    v = np.asarray(values, float)
    order = np.argsort(p)
    p, v = p[order], v[order]
    v = np.maximum.accumulate(v)  # enforce monotonic values

    u = np.clip(np.asarray(u, float), 1e-9, 1 - 1e-9)
    out = np.interp(u, p, v)  # linear inside; beyond the edges np.interp gives a plateau

    # right tail: exponential extrapolation from the two highest points
    hi = u > p[-1]
    if hi.any():
        if len(p) >= 2 and v[-1] > v[-2] and p[-1] < 1.0:
            t = -np.log1p(-p[-2:])
            slope = (v[-1] - v[-2]) / max(t[1] - t[0], 1e-9)
        else:
            slope = 0.0
        t_last = -np.log1p(-p[-1])
        out[hi] = v[-1] + slope * (-np.log1p(-u[hi]) - t_last)

    # left tail: linear to 0 as u->0
    lo = u < p[0]
    if lo.any() and p[0] > 0:
        out[lo] = v[0] * (u[lo] / p[0])

    return np.clip(out, 0.0, None)


def quantile_of_sum(
    month_points: list[tuple[np.ndarray, np.ndarray]],
    target: float,
    rho: float = 0.5,
    n_samples: int = 20000,
    seed: int = 0,
) -> float:
    """target quantile of the sum of L per-month distributions.

    Args:
        month_points: list of (percentiles, values) - reference points Q_m per month.
        target: desired quantile of the sum (0..1).
        rho: equicorrelation across months (0=independent, 1=comonotonic).
        n_samples: number of Monte Carlo samples.
        seed: fixed seed - deterministic output.
    """
    L = len(month_points)
    if L == 0:
        return 0.0
    if L == 1:
        p, v = month_points[0]
        return float(_inv_cdf(p, v, np.array([target]))[0])

    rng = np.random.default_rng(seed)
    r = float(np.clip(rho, 0.0, 0.999))
    # equicorrelated Gaussian copula via a single common factor
    common = rng.standard_normal((n_samples, 1))
    idio = rng.standard_normal((n_samples, L))
    g = np.sqrt(r) * common + np.sqrt(1.0 - r) * idio  # corr(g_i,g_j)=r
    u = _norm_cdf(g)

    s = np.zeros(n_samples)
    for m, (p, v) in enumerate(month_points):
        s += _inv_cdf(p, v, u[:, m])
    return float(np.quantile(s, target))


def _month_points_for_row(row: pd.Series, tier: str) -> tuple[np.ndarray, np.ndarray]:
    """Reference points of the month's quantile function from the forecast row + tier semantics."""
    pa, pb = TIER_UPPER_PCT.get(tier, (0.80, 0.95))
    pcs = [0.5, pa, pb]
    vals = [float(row["pred"]), float(row["pred_hi_80"]), float(row["pred_hi_95"])]

    lo = TIER_LOWER_PCT.get(tier)
    if lo is not None:
        la, lb = lo
        lo80 = float(row.get("pred_lo_80", 0.0) or 0.0)
        lo95 = float(row.get("pred_lo_95", 0.0) or 0.0)
        if lo80 > 0:
            pcs.append(la); vals.append(lo80)
        if lo95 > 0:
            pcs.append(lb); vals.append(lo95)
    return np.array(pcs, float), np.array(vals, float)


def recommend_order_qsum(
    fc_lead: pd.DataFrame,
    tier_map: dict[str, str],
    rho: float = 0.5,
    n_samples: int = 20000,
    seed: int = 0,
    target_by_tier: dict[str, float] | None = None,
) -> pd.Series:
    """Order = quantile of the sum over the lead window, per unique_id (fix A for a DataFrame).

    Args:
        fc_lead: per-month forecast for the first L months (unique_id, ds, pred,
                 pred_hi_80, pred_hi_95[, pred_lo_*]).
        tier_map: unique_id -> tier (A/B/C/NEW) - sets the quantile semantics and target.
        rho: month correlation.
        target_by_tier: override the target service level (fix B); defaults to
                        TIER_TARGET (keeps each tier's current effective level).
    """
    target_by_tier = target_by_tier or TIER_TARGET
    orders: dict[str, float] = {}
    for uid, g in fc_lead.groupby("unique_id", sort=False):
        tier = tier_map.get(uid, "NEW")
        tgt = target_by_tier.get(tier, 0.80)
        g = g.sort_values("ds")
        month_points = [_month_points_for_row(r, tier) for _, r in g.iterrows()]
        orders[uid] = quantile_of_sum(month_points, tgt, rho=rho, n_samples=n_samples, seed=seed)
    return pd.Series(orders, name="order")
