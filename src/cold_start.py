"""Cold-start forecast for NEW SKU (tier='NEW').

Context: SKUs with history < min_history_months, or first seen within the last
new_sku_recent_months months, fall into Tier NEW. Stats/ML models are not built
for them (too little data), yet a zero forecast loses coverage (5-10% of turnover).

Algorithm:
  1. Group established SKUs (history >= min_history_months) by
     (brand x category x channel) and compute the average monthly_qty per SKU
     over the last 12 months.
  2. For each NEW SKU:
     - if its group has >= 1 established member -> prediction = group_avg
     - otherwise -> fall back to the average monthly_qty per SKU in the channel
  3. If the SKU itself already has 1-3 observations, take
     max(rolling_avg_of_this_sku, group_average) so that large new SKUs
     (e.g. thousands of units in their first month) are not washed out by averaging.
  4. PI: q80 = avg + 0.84*std, q95 = avg + 1.64*std (normal approximation from
     the width of the group distribution). Lower bounds clipped at 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _group_stats(panel: pd.DataFrame, est_ids: list[str], static: pd.DataFrame,
                 lookback_months: int = 12) -> pd.DataFrame:
    """Per-(brand, category, channel) avg monthly qty per SKU + std.

    Only established SKUs are counted - otherwise zeros from new SKUs dilute the signal.
    """
    if not est_ids:
        return pd.DataFrame(columns=["brand", "category", "channel",
                                      "group_avg", "group_std", "n_skus"])
    # take channel only from static to avoid a channel_x/channel_y collision
    panel_in = panel[panel["unique_id"].isin(est_ids)][["unique_id", "ds", "y"]]
    df = panel_in.merge(
        static[["unique_id", "brand", "category", "channel"]],
        on="unique_id", how="left",
    )
    last_date = df["ds"].max()
    cutoff = last_date - pd.DateOffset(months=lookback_months) + pd.DateOffset(days=1)
    df = df[df["ds"] >= cutoff]
    if df.empty:
        return pd.DataFrame(columns=["brand", "category", "channel",
                                      "group_avg", "group_std", "n_skus"])

    # per-SKU avg monthly qty in window
    per_sku = (
        df.groupby(["unique_id", "brand", "category", "channel"], as_index=False)["y"]
        .mean()
        .rename(columns={"y": "sku_avg"})
    )
    g = per_sku.groupby(["brand", "category", "channel"], as_index=False).agg(
        group_avg=("sku_avg", "median"),   # median is robust to large mature SKUs (mean overstated NEW)
        group_std=("sku_avg", "std"),
        group_n_skus=("unique_id", "nunique"),
    )
    g["group_std"] = g["group_std"].fillna(0.0)
    return g


def _channel_stats(panel: pd.DataFrame, est_ids: list[str], static: pd.DataFrame,
                   lookback_months: int = 12) -> pd.DataFrame:
    """Fallback: avg monthly qty per SKU by channel (used when the
    (brand x category x channel) group has no established neighbors)."""
    if not est_ids:
        return pd.DataFrame(columns=["channel", "chan_avg", "chan_std", "n_skus"])
    panel_in = panel[panel["unique_id"].isin(est_ids)][["unique_id", "ds", "y"]]
    df = panel_in.merge(static[["unique_id", "channel"]], on="unique_id", how="left")
    last_date = df["ds"].max()
    cutoff = last_date - pd.DateOffset(months=lookback_months) + pd.DateOffset(days=1)
    df = df[df["ds"] >= cutoff]
    if df.empty:
        return pd.DataFrame(columns=["channel", "chan_avg", "chan_std", "n_skus"])
    per_sku = (
        df.groupby(["unique_id", "channel"], as_index=False)["y"].mean()
        .rename(columns={"y": "sku_avg"})
    )
    g = per_sku.groupby("channel", as_index=False).agg(
        chan_avg=("sku_avg", "median"),   # median is robust (mean overstated NEW via large mature SKUs)
        chan_std=("sku_avg", "std"),
        chan_n_skus=("unique_id", "nunique"),
    )
    g["chan_std"] = g["chan_std"].fillna(0.0)
    return g


def _sku_recent_avg(panel: pd.DataFrame, new_ids: list[str], window: int = 3) -> pd.DataFrame:
    """Rolling avg over the last `window` non-zero months of each NEW SKU.

    If a SKU has 0-1 observations and it is large (>= 2x the group average),
    it pulls the forecast up via max() - see cold_start_forecast.
    """
    if not new_ids:
        return pd.DataFrame(columns=["unique_id", "sku_recent_avg", "sku_recent_n"])
    df = panel[panel["unique_id"].isin(new_ids)].copy()
    last_date = df["ds"].max()
    cutoff = last_date - pd.DateOffset(months=window) + pd.DateOffset(days=1)
    df_recent = df[df["ds"] >= cutoff]
    rows = []
    for uid, g in df_recent.groupby("unique_id"):
        nz = g[g["y"] > 0]
        if nz.empty:
            rows.append({"unique_id": uid, "sku_recent_avg": 0.0, "sku_recent_n": 0})
        else:
            rows.append({"unique_id": uid, "sku_recent_avg": float(nz["y"].mean()),
                         "sku_recent_n": int(len(nz))})
    return pd.DataFrame(rows)


def cold_start_forecast(
    panel: pd.DataFrame,
    static: pd.DataFrame,
    tiers: pd.DataFrame,
    horizon: int,
    lookback_months: int = 12,
    recent_sku_window: int = 3,
) -> pd.DataFrame:
    """Forecast for NEW SKU via group average (brand x category x channel).

    Args:
        panel: monthly_panel with y per (SKU, channel, ds).
        static: static_features (needs brand, category, channel).
        tiers: output of compute_tiers with a 'tier' column (NEW for newcomers).
        horizon: how many months ahead to forecast.
        lookback_months: window for computing group averages.
        recent_sku_window: how many recent months to consider for the NEW SKU itself.

    Returns:
        DataFrame [unique_id, ds, pred, pred_lo_80, pred_hi_80, pred_lo_95, pred_hi_95].
    """
    pred_cols = ["unique_id", "ds", "pred", "pred_lo_80", "pred_hi_80",
                 "pred_lo_95", "pred_hi_95"]
    new_ids = tiers.loc[tiers["tier"] == "NEW", "unique_id"].tolist()
    if not new_ids:
        return pd.DataFrame(columns=pred_cols)

    est_ids = tiers.loc[tiers["tier"].isin(["A", "B", "C"]), "unique_id"].tolist()

    g_stats = _group_stats(panel, est_ids, static, lookback_months)
    c_stats = _channel_stats(panel, est_ids, static, lookback_months)
    if "group_n_skus" not in g_stats.columns:
        g_stats["group_n_skus"] = 0
    if "chan_n_skus" not in c_stats.columns:
        c_stats["chan_n_skus"] = 0
    sku_self = _sku_recent_avg(panel, new_ids, window=recent_sku_window)

    new_meta = static[static["unique_id"].isin(new_ids)][
        ["unique_id", "brand", "category", "channel"]
    ].copy()
    new_meta = new_meta.merge(g_stats, on=["brand", "category", "channel"], how="left")
    new_meta = new_meta.merge(c_stats, on="channel", how="left")
    new_meta = new_meta.merge(sku_self, on="unique_id", how="left")

    # choose the base prediction:
    #   - group_avg if there are established neighbors
    #   - else chan_avg
    #   - else 0 (no group and no channel - very rare)
    has_group = new_meta["group_avg"].notna() & (new_meta["group_n_skus"].fillna(0) >= 1)
    base = np.where(has_group, new_meta["group_avg"], new_meta["chan_avg"])
    base = pd.Series(base, index=new_meta.index).fillna(0.0)
    base_std = np.where(has_group, new_meta["group_std"], new_meta["chan_std"])
    base_std = pd.Series(base_std, index=new_meta.index).fillna(0.0)

    # Choose pred, prioritizing the NEW SKU's OWN signal over the group average.
    # The established group systematically overstates new items (mature SKUs are
    # larger) - max() used to make this worse, giving +557% overforecast on backtest.
    #   * sku_recent_n >= 2 -> trust the SKU's own data (reliable signal)
    #   * else -> shrunk group: new items start below their mature neighbors
    GROUP_SHRINK = 0.7
    sku_avg = new_meta["sku_recent_avg"].fillna(0.0)
    sku_n = new_meta["sku_recent_n"].fillna(0)
    has_sku_signal = sku_n >= 2
    shrunk_base = base * GROUP_SHRINK
    pred = np.where(has_sku_signal, sku_avg, shrunk_base)
    pred = pd.Series(pred, index=new_meta.index).clip(lower=0.0)

    # New-item sigma: floor 0.5*pred (minimum uncertainty), cap 1.2*pred.
    # group_std is the spread of MEANS across DIFFERENT SKUs in a heterogeneous
    # group, not the volatility of a single new item - it inflated PI to 12x actual
    # (NEW cov_hi80=0.98 at nominal 0.80, hi80/actual=12.75x). The cap removes that.
    # For pred~0 (no own level) sigma is scaled by a "typical new item".
    SIGMA_FLOOR, SIGMA_CAP = 0.5, 1.2
    pp = pred.clip(lower=0.0)
    typical = float(pp[pp > 0].median()) if (pp > 0).any() else 0.0
    eff_std = np.where(
        pp > 0,
        np.clip(base_std, SIGMA_FLOOR * pp, SIGMA_CAP * pp),
        np.clip(base_std, 0.0, SIGMA_CAP * typical),
    )
    eff_std = pd.Series(eff_std, index=new_meta.index)

    last_date = panel["ds"].max()
    future_dates = pd.date_range(last_date + pd.DateOffset(months=1), periods=horizon, freq="MS")

    rows = []
    for i, r in new_meta.iterrows():
        mu = float(max(pred.iloc[i], 0.0))
        sigma = float(max(eff_std.iloc[i], 0.0))
        lo80 = max(mu - 0.84 * sigma, 0.0)
        hi80 = max(mu + 0.84 * sigma, mu)
        lo95 = max(mu - 1.64 * sigma, 0.0)
        hi95 = max(mu + 1.64 * sigma, mu)
        for ds in future_dates:
            rows.append({
                "unique_id": r["unique_id"],
                "ds": ds,
                "pred": mu,
                "pred_lo_80": lo80,
                "pred_hi_80": hi80,
                "pred_lo_95": lo95,
                "pred_hi_95": hi95,
            })
    return pd.DataFrame(rows, columns=pred_cols)


if __name__ == "__main__":
    from src.utils import load_config, processed_path
    from src.tiers import compute_tiers, TierConfig, tier_summary

    cfg = load_config()
    panel = pd.read_parquet(processed_path("monthly_panel.parquet", cfg))
    static = pd.read_parquet(processed_path("static_features.parquet", cfg))
    tcfg = cfg.get("tiers", {})
    fcfg = cfg.get("filters", {})
    tiers = compute_tiers(panel, static, TierConfig(
        a_cutoff=tcfg.get("a_cutoff", 0.80),
        b_cutoff=tcfg.get("b_cutoff", 0.95),
        lookback_months=tcfg.get("lookback_months", 12),
        min_history_months=fcfg.get("min_history_months", 18),
        new_sku_recent_months=fcfg.get("new_sku_recent_months", 3),
    ))
    print(tier_summary(tiers))
    fc = cold_start_forecast(panel, static, tiers, horizon=cfg["forecast"]["horizon"])
    print(fc.head(20))
    print("rows:", len(fc), "skus:", fc["unique_id"].nunique())
