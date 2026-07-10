"""Order-level backtest - measures the ORDER RECOMMENDATION over a lead period
against the actually realized total demand over the same period.

Why a separate module. All current metrics (RMSSE / WSPL / coverage in `_eval.py`)
are computed on the monthly `ensemble_cv` and NEVER touch `order_recommendation.xlsx`.
But the main business error lives exactly there: `recommend.build_recommendation`
takes `Sum_m pred_hi_80(month m)` - the sum of monthly upper quantiles - instead of
the quantile of the SUM of demand over the lead period. These two quantities are not
equal (they match only under perfect month correlation), and the gap structurally
hits the intermittent tail. So any fix in `recommend.py` is INVISIBLE to RMSSE/WSPL:
it does not touch `ensemble_cv`.

This module closes that gap. For an as-of origin:
  * build the recommendation L months ahead (with any order policy),
  * compare it with the sum of actual `y` over the same L months from `monthly_panel`,
  * measure what procurement cares about - fill rate / stockout / over-order - by tier.

That gives the quantile-of-sum fix a NUMBER that shows it worked.

Order policies (`order_fn`) are pluggable: the same forecast panel is run through both
the old logic (`order_sum_of_quantiles`) and the new one, on ONE forecast -> the metric
difference is the clean effect of the fix, with no noise from retraining.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

PANEL = "data/processed/monthly_panel.parquet"
STATIC = "data/processed/static_features.parquet"

# Order-policy type: (forecast over lead window, safety_quantile) -> Series[unique_id -> order]
OrderFn = Callable[[pd.DataFrame, float], pd.Series]


# --------------------------------------------------------------------------- #
#  Order policies: from the monthly forecast over the lead window -> order
# --------------------------------------------------------------------------- #
def order_sum_of_quantiles(fc_lead: pd.DataFrame, safety_quantile: float = 0.80) -> pd.Series:
    """CURRENT (buggy) logic of `recommend.build_recommendation`.

    `recommended_order = Sum_m pred_hi_{q}(month m)` - the sum of monthly upper
    quantiles. This is the baseline the fix is measured against.
    """
    safety_col = f"pred_hi_{int(safety_quantile * 100)}"
    _require(fc_lead, [safety_col])
    return fc_lead.groupby("unique_id")[safety_col].sum()


def order_median_only(fc_lead: pd.DataFrame, safety_quantile: float = 0.80) -> pd.Series:
    """Reference without safety stock - order = Sum median. Shows the bare shortfall."""
    _require(fc_lead, ["pred"])
    return fc_lead.groupby("unique_id")["pred"].sum()


def make_quantile_of_sum(
    rho: float = 0.5,
    n_samples: int = 20000,
    seed: int = 0,
    target_by_tier: dict[str, float] | None = None,
) -> OrderFn:
    """Fix A as an order policy: quantile of the SUM instead of the sum of quantiles.

    Reconstructs the monthly distribution from the quantiles (tier semantics) and
    convolves via Monte Carlo with month correlation `rho`. Requires a `tier` column
    in the forecast. `target_by_tier=None` keeps each tier's current effective service
    level (isolates the effect of A from business decision B).
    """
    from src.quantile_sum import recommend_order_qsum

    def policy(fc_lead: pd.DataFrame, safety_quantile: float = 0.80) -> pd.Series:
        _require(fc_lead, ["tier", "pred", "pred_hi_80", "pred_hi_95"])
        tier_map = fc_lead.drop_duplicates("unique_id").set_index("unique_id")["tier"].to_dict()
        return recommend_order_qsum(fc_lead, tier_map, rho=rho, n_samples=n_samples,
                                    seed=seed, target_by_tier=target_by_tier)

    return policy


# --------------------------------------------------------------------------- #
#  Core: order vs realized demand over the lead window
# --------------------------------------------------------------------------- #
def order_backtest(
    fc_tiered: pd.DataFrame,
    panel: pd.DataFrame,
    lead: int = 6,
    safety_quantile: float = 0.80,
    order_fn: OrderFn = order_sum_of_quantiles,
    stock: pd.Series | None = None,
) -> pd.DataFrame:
    """Per-SKU comparison of order vs actuals over the first `lead` forecast months.

    Args:
        fc_tiered: monthly forecast (unique_id, ds, pred, pred_hi_80, pred_hi_95,
                   tier, ...) starting at origin+1. Exactly what feeds build_recommendation.
        panel:     monthly_panel - actual `y` by unique_id x ds (ground truth).
        lead:      L months of production lead.
        order_fn:  order policy (see above).
        stock:     optional current_stock per unique_id - order is computed net.

    Returns:
        DataFrame index=unique_id, columns: order, realized, tier, short, over.
    """
    fc = fc_tiered.copy()
    fc["ds"] = pd.to_datetime(fc["ds"])
    fc = fc.sort_values(["unique_id", "ds"])

    # first `lead` forecast months of each series
    fc_lead = fc.groupby("unique_id", group_keys=False, sort=False).head(lead)
    lead_months = sorted(pd.to_datetime(fc_lead["ds"]).unique())[:lead]

    order = order_fn(fc_lead, safety_quantile).rename("order")

    # actuals over the SAME calendar months as the forecast lead window
    panel = panel.copy()
    panel["ds"] = pd.to_datetime(panel["ds"])
    fact = (
        panel[panel["ds"].isin(lead_months)]
        .groupby("unique_id")["y"].sum().rename("realized")
    )

    df = pd.concat([order, fact], axis=1).fillna(0.0)

    tier = fc.drop_duplicates("unique_id").set_index("unique_id")["tier"]
    df["tier"] = df.index.to_series().map(tier).fillna("NEW")

    if stock is not None:
        df["order"] = (df["order"] - df.index.to_series().map(stock).fillna(0.0)).clip(lower=0)

    df["short"] = (df["realized"] - df["order"]).clip(lower=0)   # under-order -> stockout
    df["over"] = (df["order"] - df["realized"]).clip(lower=0)    # over-order -> frozen inventory
    return df


def _aggregate(df: pd.DataFrame) -> dict:
    """Aggregates the per-SKU table into overall + per-tier metrics."""
    def block(g: pd.DataFrame) -> dict:
        realized = g["realized"].sum()
        return {
            "n_sku": int(len(g)),
            "sku_stockout_rate": round(float((g["short"] > 0).mean()), 3),   # share of SKUs in shortage
            "unit_fill_rate": round(float(1 - g["short"].sum() / max(realized, 1)), 3),  # share of demand covered
            "over_order_ratio": round(float(g["over"].sum() / max(realized, 1)), 3),     # over-order / demand
            "realized": int(realized),
            "ordered": int(g["order"].sum()),
        }

    tier_order = ["A", "B", "C", "NEW"]
    per_tier = {t: block(g) for t, g in df.groupby("tier")}
    per_tier = {t: per_tier[t] for t in tier_order if t in per_tier}
    return {"overall": block(df), "per_tier": per_tier}


# --------------------------------------------------------------------------- #
#  Rolling over several origins + policy comparison
# --------------------------------------------------------------------------- #
def rolling_order_eval(
    forecasts_by_origin: dict[str, str | Path],
    panel_path: str | Path = PANEL,
    lead: int = 6,
    safety_quantile: float = 0.80,
    order_fn: OrderFn = order_sum_of_quantiles,
    stock: pd.Series | None = None,
) -> dict:
    """Runs order_backtest over a set of origin forecasts and averages the metrics.

    Args:
        forecasts_by_origin: {origin_label: path to the tiered forecast as of origin}.
                             Each forecast must cover the lead months for which the
                             panel has actuals.
    """
    panel = pd.read_parquet(panel_path)
    per_origin = {}
    frames = []
    for origin, path in forecasts_by_origin.items():
        fc = pd.read_parquet(path)
        df = order_backtest(fc, panel, lead, safety_quantile, order_fn, stock)
        per_origin[origin] = _aggregate(df)
        df = df.assign(origin=origin)
        frames.append(df)

    pooled = pd.concat(frames) if frames else pd.DataFrame(columns=["realized", "short", "over", "tier"])
    return {
        "n_origins": len(forecasts_by_origin),
        "origins": list(forecasts_by_origin.keys()),
        "pooled": _aggregate(pooled) if len(pooled) else {},
        "per_origin": per_origin,
    }


def _fmt_block(name: str, b: dict) -> str:
    if not b:
        return f"  {name}: (no data)"
    return (f"  {name:<5} n={b['n_sku']:<4} "
            f"stockout_SKU={b['sku_stockout_rate']:.1%}  "
            f"fill(unit)={b['unit_fill_rate']:.1%}  "
            f"over={b['over_order_ratio']:.1%}  "
            f"[actual={b['realized']:,} order={b['ordered']:,}]")


def print_report(res: dict, title: str = "") -> None:
    print(f"\n=== ORDER-LEVEL BACKTEST {title} ===")
    print(f"  origins ({res['n_origins']}): {', '.join(res['origins'])}")
    pooled = res.get("pooled", {})
    if pooled:
        print("  -- pooled across all origins --")
        print(_fmt_block("ALL", pooled["overall"]))
        for t, b in pooled["per_tier"].items():
            print(_fmt_block(t, b))


def _require(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"eval_recommendation: forecast is missing columns {missing}; "
                       f"present {[c for c in df.columns if c.startswith('pred')]}")
