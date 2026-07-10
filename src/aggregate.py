"""Aggregate daily -> monthly at the (item_id, channel) level.

Outputs:
  * monthly_panel.parquet - columns ['unique_id', 'ds', 'y', 'item_id', 'channel']
    where unique_id = "{item_id}||{channel}", ds = month start, y = sum(qty).
  * static_features.parquet - static per-series features (channel, main region, price).
  * client_shares.parquet - historical client shares per (item_id, channel) over the
    last `lookback_months` months - used by disaggregate.py.

Filters:
  * min_recent_sales: minimum units over the last 12 months (drops dead SKUs)
  * max_inactive_months: trailing all-zero months; series dropped if exceeded
  * Series start at their first non-zero month; no leading NaN allowed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import load_config, processed_path


def _make_unique_id(item: pd.Series, chan: pd.Series) -> pd.Series:
    return item.astype(str).str.strip() + "||" + chan.astype(str).str.strip()


def _drop_incomplete_trailing_month(
    df: pd.DataFrame, date_col: str = "date", min_coverage: float = 0.9
) -> pd.DataFrame:
    """Drop the last calendar month if the export cuts off mid-month.

    A partial month (e.g. data only up to the 19th) understates the final point of
    every series and drags the whole forecast down - especially on lumpy channels.
    The min_coverage=0.9 threshold leaves "almost full" months (29/31 days) intact.
    """
    last = df[date_col].max()
    if pd.isna(last):
        return df
    coverage = last.day / last.days_in_month
    if coverage < min_coverage:
        first_of_last = last.replace(day=1)
        kept = df[df[date_col] < first_of_last]
        new_last = kept[date_col].max()
        print(
            f"  [data] incomplete {first_of_last:%Y-%m} ({last.day}/{last.days_in_month} days, "
            f"coverage {coverage:.0%}) dropped; last full month {new_last:%Y-%m}"
        )
        return kept
    return df


def aggregate_to_monthly(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """daily transactions -> long monthly panel per (item_id, channel).

    Every series runs from its own first_nonzero to the GLOBAL last_date - this
    gives a single future horizon after sf.predict() for all series. Otherwise SKUs
    that stopped selling N months ago would get a forecast starting from stale dates,
    which is unusable for order recommendation over the upcoming lead period.
    """
    freq = cfg["aggregate"]["freq"]  # MS
    group_cols = cfg["aggregate"]["group_by"]  # ['item_id','channel']

    df = df.copy()
    df = _drop_incomplete_trailing_month(df)
    df["ds"] = df["date"].dt.to_period("M").dt.to_timestamp()
    monthly = (
        df.groupby(group_cols + ["ds"], as_index=False)["qty"].sum()
        .rename(columns={"qty": "y"})
    )

    global_end = monthly["ds"].max()

    out_rows = []
    for keys, grp in monthly.groupby(group_cols, sort=False):
        grp = grp.sort_values("ds")
        first_nonzero = grp.loc[grp["y"] > 0, "ds"].min()
        if pd.isna(first_nonzero):
            continue
        full_idx = pd.date_range(first_nonzero, global_end, freq=freq)
        grp = (
            grp.set_index("ds")
            .reindex(full_idx, fill_value=0)
            .rename_axis("ds")
            .reset_index()
        )
        if not isinstance(keys, tuple):
            keys = (keys,)
        for col, val in zip(group_cols, keys):
            grp[col] = val
        out_rows.append(grp)

    panel = pd.concat(out_rows, ignore_index=True)
    panel["unique_id"] = _make_unique_id(panel["item_id"], panel["channel"])
    return panel[["unique_id", "ds", "y"] + group_cols]


def apply_filters(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Drop dead series.

    Cold-start NEW SKUs (history < min_history_months) use relaxed thresholds:
    min_history_months is not enforced and min_recent_sales is replaced by
    new_sku_min_recent_sales. This lets large new items enter the panel and then
    Tier NEW (see src/cold_start.py).
    """
    f = cfg["filters"]
    min_recent_sales = f["min_recent_sales"]
    max_inactive_months = f["max_inactive_months"]
    min_history_months = f.get("min_history_months", 0)
    new_sku_min_recent_sales = f.get("new_sku_min_recent_sales", min_recent_sales)

    last_date = panel["ds"].max()
    recent_cutoff = last_date - pd.DateOffset(months=12)

    # last_active per series
    active = panel[panel["y"] > 0].groupby("unique_id")["ds"].max()

    # total_recent per series - sum of y over the last 12 months
    recent_mask = panel["ds"] >= recent_cutoff
    total_recent = panel.loc[recent_mask].groupby("unique_id")["y"].sum()

    history_len = panel.groupby("unique_id").size()

    stats = pd.DataFrame({
        "last_active": active,
        "total_recent": total_recent,
        "history_months": history_len,
    }).fillna({"total_recent": 0.0})

    stats["months_inactive"] = (
        (last_date.to_period("M") - stats["last_active"].dt.to_period("M"))
        .apply(lambda x: x.n if pd.notna(x) else np.inf)
    )

    # NEW SKU: history < min_history_months. They use the relaxed min_recent_sales
    # threshold, and the min_history_months requirement is waived.
    is_new = stats["history_months"] < min_history_months
    base_recent_ok = stats["total_recent"] >= min_recent_sales
    new_recent_ok = stats["total_recent"] >= new_sku_min_recent_sales
    not_inactive = stats["months_inactive"] <= max_inactive_months
    history_ok = stats["history_months"] >= min_history_months

    keep_established = (~is_new) & base_recent_ok & not_inactive & history_ok
    keep_new = is_new & new_recent_ok & not_inactive
    keep = stats[keep_established | keep_new].index

    return panel[panel["unique_id"].isin(keep)].reset_index(drop=True)


def build_static_features(df_clean: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Static per-unique_id features: channel, main region, mean price."""
    df = df_clean.copy()
    df["unique_id"] = _make_unique_id(df["item_id"], df["channel"])
    df = df[df["unique_id"].isin(panel["unique_id"].unique())]

    main_region = (
        df.groupby("unique_id")["region"]
        .agg(lambda s: s.mode().iat[0] if not s.mode().empty else "Unknown")
    )
    mean_price = df.groupby("unique_id")["price"].mean().round(2)

    chan = df.groupby("unique_id")["channel"].first()
    item = df.groupby("unique_id")["item_id"].first()

    cols = {
        "unique_id": item.index,
        "item_id": item.values,
        "channel": chan.values,
        "region": main_region.reindex(item.index).values,
        "price": mean_price.reindex(item.index).fillna(0.0).values,
    }
    for c in ("brand", "category", "subcategory", "item_name"):
        if c in df.columns:
            first = df.groupby("unique_id")[c].first()
            cols[c] = first.reindex(item.index).fillna("Unknown").values
    static = pd.DataFrame(cols)
    return static.reset_index(drop=True)


def build_client_shares(df_clean: pd.DataFrame, panel: pd.DataFrame, lookback_months: int = 12) -> pd.DataFrame:
    """Client shares within (item_id, channel) over the last `lookback_months`, by units.

    Used to disaggregate the monthly forecast into per-client at output time.
    """
    df = df_clean.copy()
    df["unique_id"] = _make_unique_id(df["item_id"], df["channel"])
    df = df[df["unique_id"].isin(panel["unique_id"].unique())]
    last_date = df["date"].max()
    cutoff = last_date - pd.DateOffset(months=lookback_months)
    recent = df[df["date"] >= cutoff]

    totals = recent.groupby(["unique_id", "client"])["qty"].sum().reset_index()
    group_total = totals.groupby("unique_id")["qty"].transform("sum")
    totals["share"] = np.where(group_total > 0, totals["qty"] / group_total, 0.0)
    return totals.rename(columns={"qty": "qty_recent"})


def main() -> None:
    from src.data import load_cleaned
    cfg = load_config()
    df = load_cleaned(cfg)

    panel = aggregate_to_monthly(df, cfg)
    panel = apply_filters(panel, cfg)
    static = build_static_features(df, panel)
    shares = build_client_shares(df, panel)

    panel.to_parquet(processed_path("monthly_panel.parquet", cfg), index=False)
    static.to_parquet(processed_path("static_features.parquet", cfg), index=False)
    shares.to_parquet(processed_path("client_shares.parquet", cfg), index=False)

    print(f"monthly_panel: {len(panel):,} rows, {panel['unique_id'].nunique()} series")
    print(f"date range: {panel['ds'].min().date()} - {panel['ds'].max().date()}")
    print(f"static_features: {len(static)} rows")
    print(f"client_shares: {len(shares)} rows")


if __name__ == "__main__":
    main()
