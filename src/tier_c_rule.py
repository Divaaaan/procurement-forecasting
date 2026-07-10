"""Tier C: rule-based safety stock, no ML.

For tail series (the last ~5% of revenue) guessing the exact month is
pointless. The business question is: "how much to order for an N-month lead
time so that it suffices with 80% probability".

Formula: safety_q80_per_month = quantile(monthly_sales_last_12m, 0.80)
         total_order = safety_q80_per_month x lead_time_months

This yields a flat pred (median) and safety bound (q80) for every month of the
horizon - with no claim to seasonality. For the tail that is adequate: the
month-to-month variation of these SKUs exceeds any systematic signal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def tier_c_forecast(
    panel: pd.DataFrame,
    tiers: pd.DataFrame,
    horizon: int,
    safety_quantile: float = 0.80,
    lookback_months: int = 12,
) -> pd.DataFrame:
    """Plain quantile-based forecast for C-tier series.

    Returns:
        DataFrame [unique_id, ds, pred, pred_hi_80, pred_hi_95] - pred and upper
        bounds for every month of the horizon (one value repeated horizon times).
        Lower bounds = 0 (a lower bound is meaningless for a closed-form quantile).
    """
    c_ids = tiers.loc[tiers["tier"] == "C", "unique_id"].tolist()
    if not c_ids:
        return pd.DataFrame(columns=["unique_id", "ds", "pred", "pred_lo_80", "pred_hi_80", "pred_lo_95", "pred_hi_95"])

    last_date = panel["ds"].max()
    cutoff = last_date - pd.DateOffset(months=lookback_months) + pd.DateOffset(days=1)
    recent = panel[(panel["unique_id"].isin(c_ids)) & (panel["ds"] >= cutoff)]

    stats = recent.groupby("unique_id")["y"].agg(
        median="median",
        q80=lambda s: float(np.quantile(s, safety_quantile)),
        q95=lambda s: float(np.quantile(s, 0.95)),
    ).reset_index()

    future_dates = pd.date_range(last_date + pd.DateOffset(months=1), periods=horizon, freq="MS")

    rows = []
    for _, r in stats.iterrows():
        for ds in future_dates:
            rows.append({
                "unique_id": r["unique_id"],
                "ds": ds,
                "pred": float(r["median"]),
                "pred_lo_80": 0.0,
                "pred_hi_80": float(r["q80"]),
                "pred_lo_95": 0.0,
                "pred_hi_95": float(r["q95"]),
            })
    return pd.DataFrame(rows)
