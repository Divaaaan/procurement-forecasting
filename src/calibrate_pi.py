"""PI calibration - ASYMMETRIC (separate lo/hi) for one-sided coverage.

Previously: a symmetric multiplier k around center=(lo+hi)/2 targeting TWO-SIDED
interval coverage. On right-skewed intermittent demand this places both bounds off
and optimizes the wrong quantity - for safety stock what matters is the UPPER
one-sided quantile. In addition, Vincentization in the ensemble collapses the
cross-model spread symmetrically.

Now hi and lo are calibrated SEPARATELY, each toward its own one-sided coverage
(hi -> (1+level)/2, lo -> (1-level)/2), respecting the asymmetry. k_hi and k_lo are
independent half-width multipliers around center. This is a conformal-like fit of the
upper and lower bounds to their nominal percentiles (for level=80: hi->p90, lo->p10).

Works per (unique_id, level) with robust shrinkage toward the Syntetos-Boylan class
quantile.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(((y >= lo) & (y <= hi)).mean())


def compute_scale_factors(
    cv_df: pd.DataFrame,
    pred_col: str,
    levels: list[int],
    classes_df: pd.DataFrame,
) -> pd.DataFrame:
    """For each (series, level) - separate half-width multipliers k_hi, k_lo for the PI.

    hi_new = center + half*k_hi  calibrated toward one-sided coverage (1+level)/2;
    lo_new = center + half*k_lo  toward (1-level)/2. Returns a long df:
    unique_id, level, k_hi, k_lo.
    """
    cv = cv_df.merge(classes_df[["unique_id", "class"]], on="unique_id", how="left")
    rows = []

    for lvl in levels:
        lo_col = f"{pred_col}-lo-{lvl}"
        hi_col = f"{pred_col}-hi-{lvl}"
        if lo_col not in cv.columns or hi_col not in cv.columns:
            continue
        two = lvl / 100.0
        t_hi = (1.0 + two) / 2.0   # 0.90 for level=80
        t_lo = (1.0 - two) / 2.0   # 0.10 for level=80

        d = cv[["unique_id", "class", "y", pred_col, lo_col, hi_col]].dropna().copy()
        d["center"] = (d[lo_col] + d[hi_col]) / 2.0
        d["half"] = (d[hi_col] - d[lo_col]) / 2.0
        # normalized deviation of actual from center; >0 above center, <0 below
        d["r"] = (d["y"] - d["center"]) / d["half"].replace(0, np.nan)

        # per-class robust multipliers (per-series median is too noisy on short history)
        per_class = {}
        for cls, grp in d.groupby("class"):
            r = grp["r"].replace([np.inf, -np.inf], np.nan).dropna()
            if len(r) < 3:
                per_class[cls] = (1.0, -1.0)
            else:
                per_class[cls] = (float(np.quantile(r, t_hi)), float(np.quantile(r, t_lo)))

        for uid, grp in d.groupby("unique_id"):
            cls = grp["class"].iloc[0]
            khi_c, klo_c = per_class.get(cls, (1.0, -1.0))
            r = grp["r"].replace([np.inf, -np.inf], np.nan).dropna()
            if len(grp) >= 10 and len(r) >= 6:
                # 60% individual + 40% class (robust shrinkage), as in the previous version
                khi = 0.6 * float(np.quantile(r, t_hi)) + 0.4 * khi_c
                klo = 0.6 * float(np.quantile(r, t_lo)) + 0.4 * klo_c
            else:
                khi, klo = khi_c, klo_c
            # hi-multiplier is positive (bound above center), lo-multiplier is negative.
            khi = float(np.clip(khi, 0.3, 5.0))
            klo = float(np.clip(klo, -5.0, -0.05))
            rows.append({"unique_id": uid, "level": lvl, "k_hi": khi, "k_lo": klo})

    return pd.DataFrame(rows)


def apply_scale(
    forecast_df: pd.DataFrame,
    scales: pd.DataFrame,
    pred_col: str,
    levels: list[int],
) -> pd.DataFrame:
    """Apply the separate k_hi/k_lo multipliers to the PI bounds around center."""
    df = forecast_df.copy()
    for lvl in levels:
        lo_col = f"{pred_col}-lo-{lvl}"
        hi_col = f"{pred_col}-hi-{lvl}"
        if lo_col not in df.columns or hi_col not in df.columns:
            continue
        s = scales[scales["level"] == lvl].set_index("unique_id")
        k_hi = df["unique_id"].map(s["k_hi"]).fillna(1.0).to_numpy()
        k_lo = df["unique_id"].map(s["k_lo"]).fillna(-1.0).to_numpy()
        center = ((df[lo_col] + df[hi_col]) / 2).to_numpy()
        half = ((df[hi_col] - df[lo_col]) / 2).to_numpy()
        df[hi_col] = center + half * k_hi
        df[lo_col] = np.maximum(0.0, center + half * k_lo)  # k_lo is negative
    return df
