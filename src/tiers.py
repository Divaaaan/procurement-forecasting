"""ABC tier classifier for the SKU portfolio.

Built for the production-procurement use case: Tier A (top 80% of revenue) gets
individual ML/stats models, Tier B (80-95%) an aggregated forecast
(brand x channel) + historical share, Tier C (the 5% tail) a rule-based safety
stock without ML.

Computed on panel + static with a price column (or revenue when present in panel).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


TIER_A_CUTOFF = 0.80
TIER_B_CUTOFF = 0.95


@dataclass
class TierConfig:
    a_cutoff: float = TIER_A_CUTOFF
    b_cutoff: float = TIER_B_CUTOFF
    lookback_months: int = 12
    min_history_months: int = 18
    new_sku_recent_months: int = 3


def compute_tiers(panel: pd.DataFrame, static: pd.DataFrame, cfg: TierConfig | None = None) -> pd.DataFrame:
    """ABC + NEW classification by revenue over the last N months.

    SKUs with history < ``cfg.min_history_months`` OR first seen within the last
    ``cfg.new_sku_recent_months`` months get tier='NEW' and are excluded from
    A/B/C. They are handled by the separate cold-start path (src/cold_start.py).

    Args:
        panel: monthly_panel (unique_id, ds, y) - y in units.
        static: static_features (unique_id, channel, price, ...).
        cfg: TierConfig, default 80/95 cutoffs + min_history_months=18.

    Returns:
        DataFrame [unique_id, revenue_12m, revenue_rank, revenue_share, tier,
                   history_months, is_new].
    """
    cfg = cfg or TierConfig()
    last_date = panel["ds"].max()
    cutoff = last_date - pd.DateOffset(months=cfg.lookback_months) + pd.DateOffset(days=1)
    recent = panel[panel["ds"] >= cutoff]

    qty = recent.groupby("unique_id")["y"].sum().rename("qty_recent")
    price = static.set_index("unique_id")["price"]
    # Winsorize at p99: data-quality outliers in price wreck the revenue
    # ranking - an SKU with an anomalous price lands in Tier A on minimal qty.
    price_cap = float(price.quantile(0.99))
    price = price.clip(upper=price_cap)
    revenue = (qty * price).rename("revenue_12m").fillna(0.0)

    history_len = panel.groupby("unique_id").size().rename("history_months")
    first_active = (
        panel[panel["y"] > 0].groupby("unique_id")["ds"].min().rename("first_active")
    )
    new_cutoff = last_date - pd.DateOffset(months=cfg.new_sku_recent_months) + pd.DateOffset(days=1)

    df = revenue.reset_index().sort_values("revenue_12m", ascending=False).reset_index(drop=True)
    df = df.merge(history_len.reset_index(), on="unique_id", how="left")
    df = df.merge(first_active.reset_index(), on="unique_id", how="left")
    df["history_months"] = df["history_months"].fillna(0).astype(int)

    short_history = df["history_months"] < cfg.min_history_months
    just_appeared = df["first_active"] >= new_cutoff
    df["is_new"] = (short_history | just_appeared).fillna(True)

    # revenue_share - global share of the whole pie (NEW included)
    total = df["revenue_12m"].sum()
    df["revenue_share"] = df["revenue_12m"] / max(total, 1.0)

    # ABC cutoffs are computed among established SKUs only (NEW excluded)
    established = df[~df["is_new"]].sort_values("revenue_12m", ascending=False).reset_index(drop=True)
    est_total = established["revenue_12m"].sum()
    established["revenue_cumshare"] = (
        established["revenue_12m"].cumsum() / max(est_total, 1.0)
    )
    established["tier"] = "C"
    established.loc[established["revenue_cumshare"] <= cfg.b_cutoff, "tier"] = "B"
    established.loc[established["revenue_cumshare"] <= cfg.a_cutoff, "tier"] = "A"
    est_tier = established.set_index("unique_id")["tier"]

    df["tier"] = df["unique_id"].map(est_tier)
    df.loc[df["is_new"], "tier"] = "NEW"
    df["tier"] = df["tier"].fillna("C")

    df = df.sort_values("revenue_12m", ascending=False).reset_index(drop=True)
    df["revenue_rank"] = np.arange(1, len(df) + 1)

    return df[["unique_id", "revenue_12m", "revenue_share", "revenue_rank",
               "tier", "history_months", "is_new"]]


def tier_summary(tiers: pd.DataFrame) -> pd.DataFrame:
    """Per-tier summary - SKU counts + revenue share."""
    g = tiers.groupby("tier").agg(
        n_skus=("unique_id", "count"),
        total_revenue=("revenue_12m", "sum"),
        share=("revenue_share", "sum"),
    ).reindex(["A", "B", "C", "NEW"])
    return g


if __name__ == "__main__":
    from src.utils import load_config, processed_path
    cfg = load_config()
    panel = pd.read_parquet(processed_path("monthly_panel.parquet", cfg))
    static = pd.read_parquet(processed_path("static_features.parquet", cfg))
    tiers = compute_tiers(panel, static)
    print(tier_summary(tiers))
    print()
    print("Top-10 A:")
    print(tiers.head(10).to_string(index=False))
