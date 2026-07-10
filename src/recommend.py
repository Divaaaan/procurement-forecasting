"""Order recommendation Excel output.

Primary business output: for each (SKU x channel) it gives
  * median forecast over lead_time months (expected sales)
  * safety_q80 over the same period (upper 80% PI - the key order figure)
  * recommended_order = safety_q80 (minus current_stock when known - 0 for now)

The Excel file carries SKU metadata (brand, category, subcategory, item_name), a
tier label, and rows sorted by descending recommended_order. Single sheet, no extra
tabs - optimized for a quick open-review-order workflow.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def build_recommendation(
    forecast_sku: pd.DataFrame,
    static: pd.DataFrame,
    tiers: pd.DataFrame,
    lead_time_months: int,
    safety_quantile: float = 0.80,
    method: str = "quantile_of_sum",
    month_correlation: float = 0.5,
    service_level: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Turns the forecast into the order_recommendation.xlsx format.

    Args:
        forecast_sku: DataFrame with columns [unique_id, ds, pred, pred_hi_80, pred_hi_95, ...].
                      Uses the first `lead_time_months` future months.
        static: SKU metadata.
        tiers: ABC classification.
        lead_time_months: production lead horizon.
        safety_quantile: legacy - quantile of the pred_hi_* column for method='sum_of_quantiles'.
        method: 'quantile_of_sum' (fix A - quantile of the SUMMED demand over lead, correct) or
                'sum_of_quantiles' (legacy - sum of monthly upper quantiles, systematically
                biased: over-orders on smooth, under-orders on intermittent).
        month_correlation: rho between months for the quantile-of-sum convolution (fix A).
        service_level: target service level per tier (fix B - an explicit policy instead of
                       an artifact of two-sided PIs). None -> src.quantile_sum.TIER_TARGET.

    Returns:
        DataFrame for Excel: one row per (SKU x channel) with lead-period aggregates.
    """
    if forecast_sku.empty:
        return pd.DataFrame()

    fc = forecast_sku.copy()
    fc["ds"] = pd.to_datetime(fc["ds"])
    fc = fc.sort_values(["unique_id", "ds"])

    first_n = fc.groupby("unique_id", sort=False).head(lead_time_months).copy()

    agg = first_n.groupby("unique_id", as_index=False).agg(
        pred_median=("pred", "sum"),
        first_month=("ds", "min"),
        last_month=("ds", "max"),
    )

    if method == "quantile_of_sum":
        # Fix A: quantile of the accumulated demand over the lead period (not the sum
        # of monthly quantiles). Column semantics of pred_hi_* and the target service
        # level depend on the tier.
        from src.quantile_sum import recommend_order_qsum
        tier_map = tiers.set_index("unique_id")["tier"].to_dict()
        order = recommend_order_qsum(
            first_n, tier_map, rho=month_correlation, target_by_tier=service_level,
        )
        agg["safety_q80"] = agg["unique_id"].map(order).fillna(0.0)
    else:
        safety_col = f"pred_hi_{int(safety_quantile * 100)}"
        if safety_col not in first_n.columns:
            raise KeyError(f"{safety_col} not in forecast: available {[c for c in first_n.columns if c.startswith('pred_')]}")
        s = first_n.groupby("unique_id")[safety_col].sum()
        agg["safety_q80"] = agg["unique_id"].map(s).fillna(0.0)

    meta_cols = [c for c in ("item_id", "channel", "brand", "category", "subcategory", "item_name")
                 if c in static.columns]
    meta = static[["unique_id"] + meta_cols]

    out = agg.merge(meta, on="unique_id", how="left").merge(
        tiers[["unique_id", "tier", "revenue_rank", "revenue_12m"]], on="unique_id", how="left"
    )
    out["recommended_order"] = np.ceil(out["safety_q80"].fillna(0)).astype(int)
    out["pred_median"] = np.ceil(out["pred_median"].fillna(0)).astype(int)
    out["safety_q80"] = np.ceil(out["safety_q80"].fillna(0)).astype(int)
    out["lead_months"] = lead_time_months
    out["period_start"] = out["first_month"].dt.strftime("%Y-%m")
    out["period_end"] = out["last_month"].dt.strftime("%Y-%m")

    front = ["tier", "revenue_rank", "item_id", "brand", "category", "subcategory",
             "item_name", "channel", "period_start", "period_end", "lead_months",
             "pred_median", "safety_q80", "recommended_order", "revenue_12m"]
    front = [c for c in front if c in out.columns]
    out = out[front + [c for c in out.columns if c not in front]]
    return out.sort_values(["tier", "recommended_order"], ascending=[True, False]).reset_index(drop=True)


def write_recommendation_xlsx(rec: pd.DataFrame, out_path: Path | str) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if rec.empty:
        rec.to_excel(out_path, index=False)
        return

    with pd.ExcelWriter(out_path, engine="openpyxl") as w:
        rec.to_excel(w, index=False, sheet_name="Order plan")
        ws = w.sheets["Order plan"]
        for col_idx, col in enumerate(rec.columns, start=1):
            max_len = max(
                rec[col].astype(str).map(len).max() if len(rec) else 10,
                len(str(col)),
            )
            ws.column_dimensions[ws.cell(row=1, column=col_idx).column_letter].width = min(max_len + 2, 50)
