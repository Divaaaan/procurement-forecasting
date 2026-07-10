"""Unit tests for the M5 -> cleaned.parquet adapter (src/prepare_m5.py).

Covers the pure transforms on tiny synthetic frames. No network is used; the
real download is exercised only by an opt-in test gated on RUN_M5_DOWNLOAD=1.

Run:
    python -m pytest tests/test_prepare_m5.py -x -q
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from src.prepare_m5 import (
    CLEANED_COLUMNS,
    NON_NULL_COLUMNS,
    PRODUCT_DIM_COLUMNS,
    add_revenue,
    attach_calendar,
    build_calendar,
    build_product_dim,
    join_prices,
    melt_wide_sales,
    to_contract,
    trim_leading_zeros,
)


# --------------------------------------------------------------------------- #
# build_calendar
# --------------------------------------------------------------------------- #
def test_build_calendar_maps_row_order_to_day_key():
    raw = pd.DataFrame({
        "date": ["2011-01-29", "2011-01-30", "2011-01-31"],
        "wm_yr_wk": [11101, 11101, 11101],
    })
    cal = build_calendar(raw)
    assert list(cal["d"]) == ["d_1", "d_2", "d_3"]
    assert pd.api.types.is_datetime64_any_dtype(cal["date"])
    assert cal.loc[cal["d"] == "d_1", "date"].iloc[0] == pd.Timestamp("2011-01-29")


def test_build_calendar_survives_nonzero_index():
    raw = pd.DataFrame(
        {"date": ["2011-01-29", "2011-01-30"], "wm_yr_wk": [11101, 11101]},
        index=[7, 42],
    )
    cal = build_calendar(raw)
    assert list(cal["d"]) == ["d_1", "d_2"]


# --------------------------------------------------------------------------- #
# melt_wide_sales
# --------------------------------------------------------------------------- #
def test_melt_wide_sales_long_shape_and_dtype():
    wide = pd.DataFrame({
        "item_id": ["FOODS_1_001", "FOODS_1_002"],
        "store_id": ["CA_1", "CA_1"],
        "d_1": [0, 5],
        "d_2": [3, 0],
    })
    long = melt_wide_sales(wide, ["d_1", "d_2"])
    assert len(long) == 4  # 2 items x 2 days
    assert set(long.columns) == {"item_id", "store_id", "d", "qty"}
    assert long["qty"].dtype == np.float32
    row = long[(long["item_id"] == "FOODS_1_001") & (long["d"] == "d_2")]
    assert row["qty"].iloc[0] == 3.0


# --------------------------------------------------------------------------- #
# trim_leading_zeros
# --------------------------------------------------------------------------- #
def _series(item_id, store_id, qtys, start="2011-01-01"):
    dates = pd.date_range(start, periods=len(qtys), freq="D")
    return pd.DataFrame({
        "item_id": item_id, "store_id": store_id,
        "date": dates, "qty": np.array(qtys, dtype="float32"),
    })


def test_trim_drops_leading_zeros_keeps_interior_zeros():
    df = _series("A", "S1", [0, 0, 3, 0, 2])
    out = trim_leading_zeros(df)
    assert list(out["qty"]) == [3.0, 0.0, 2.0]  # leading 0s gone, interior 0 kept
    assert out["date"].min() == pd.Timestamp("2011-01-03")


def test_trim_is_per_group_independent():
    a = _series("A", "S1", [0, 0, 3, 0, 2])   # launches day 3
    b = _series("B", "S1", [0, 1, 0, 0, 4])   # launches day 2
    out = trim_leading_zeros(pd.concat([a, b], ignore_index=True))
    assert len(out[out["item_id"] == "A"]) == 3
    assert len(out[out["item_id"] == "B"]) == 4


def test_trim_same_item_different_store_independent():
    s1 = _series("A", "S1", [0, 0, 5])   # launches day 3
    s2 = _series("A", "S2", [7, 0, 0])   # launches day 1
    out = trim_leading_zeros(pd.concat([s1, s2], ignore_index=True))
    assert len(out[out["store_id"] == "S1"]) == 1
    assert len(out[out["store_id"] == "S2"]) == 3


def test_trim_all_zero_group_fully_dropped():
    df = _series("A", "S1", [0, 0, 0])
    assert len(trim_leading_zeros(df)) == 0


def test_trim_orders_by_date_regardless_of_input_order():
    df = _series("A", "S1", [0, 0, 3, 0, 2]).sample(frac=1.0, random_state=0)
    out = trim_leading_zeros(df)
    assert list(out["qty"]) == [3.0, 0.0, 2.0]


# --------------------------------------------------------------------------- #
# join_prices / add_revenue
# --------------------------------------------------------------------------- #
def _priceable():
    long = pd.DataFrame({
        "item_id": ["A", "A", "B"],
        "store_id": ["CA_1", "CA_1", "CA_1"],
        "wm_yr_wk": [11101, 11102, 11101],
        "qty": [2.0, 4.0, 1.0],
    })
    prices = pd.DataFrame({
        "store_id": ["CA_1", "CA_1"],
        "item_id": ["A", "A"],
        "wm_yr_wk": [11101, 11102],
        "sell_price": [10.0, 12.0],
    })
    return long, prices


def test_join_prices_matches_and_leaves_unmatched_nan():
    long, prices = _priceable()
    out = join_prices(long, prices)
    assert len(out) == len(long)  # left join preserves rows
    a1 = out[(out["item_id"] == "A") & (out["wm_yr_wk"] == 11101)]
    assert a1["price"].iloc[0] == 10.0
    b = out[out["item_id"] == "B"]
    assert pd.isna(b["price"].iloc[0])  # no listed price -> NaN


def test_add_revenue_fills_missing_price_and_multiplies():
    long, prices = _priceable()
    out = add_revenue(join_prices(long, prices))
    a2 = out[(out["item_id"] == "A") & (out["wm_yr_wk"] == 11102)]
    assert a2["revenue"].iloc[0] == pytest.approx(48.0)  # 4 * 12
    b = out[out["item_id"] == "B"]
    assert b["price"].iloc[0] == 0.0          # NaN filled to 0
    assert b["revenue"].iloc[0] == 0.0        # 1 * 0
    assert out["price"].dtype == np.float64


# --------------------------------------------------------------------------- #
# to_contract / build_product_dim
# --------------------------------------------------------------------------- #
def _enriched():
    return pd.DataFrame({
        "date": pd.to_datetime(["2013-06-01", "2013-06-02"]),
        "item_id": ["FOODS_1_001", "HOBBIES_1_002"],
        "store_id": ["CA_1", "CA_2"],
        "qty": [3.0, 1.0],
        "price": [2.5, 4.0],
        "revenue": [7.5, 4.0],
        "dept_id": ["FOODS_1", "HOBBIES_1"],
        "cat_id": ["FOODS", "HOBBIES"],
        "state_id": ["CA", "CA"],
    })


def test_to_contract_schema_and_dtypes():
    out = to_contract(_enriched())
    assert list(out.columns) == CLEANED_COLUMNS
    assert pd.api.types.is_datetime64_any_dtype(out["date"])
    for col in ["qty", "revenue", "price"]:
        assert out[col].dtype == np.float64
    for col in ["item_id", "channel", "client", "region",
                "item_name", "brand", "category", "subcategory"]:
        # object under pandas 2.x, StringDtype under pandas 3.x defaults
        assert pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col])


def test_to_contract_mapping_values():
    out = to_contract(_enriched())
    r0 = out.iloc[0]
    assert r0["channel"] == "FOODS_1"       # dept_id
    assert r0["client"] == "CA_1"           # store_id
    assert r0["region"] == "CA"             # state_id
    assert r0["subcategory"] == "FOODS_1"   # dept_id
    assert r0["category"] == "FOODS"        # cat_id
    assert r0["brand"] == "FOODS"           # cat_id
    assert r0["item_name"] == "FOODS_1_001"  # item_id
    assert r0["revenue"] == pytest.approx(7.5)


def test_to_contract_no_nulls_in_required_columns():
    out = to_contract(_enriched())
    assert out[NON_NULL_COLUMNS].notna().all().all()


def test_build_product_dim_unique_per_item():
    cleaned = to_contract(_enriched())
    # duplicate the frame -> product_dim must still be one row per item_id
    dim = build_product_dim(pd.concat([cleaned, cleaned], ignore_index=True))
    assert list(dim.columns) == PRODUCT_DIM_COLUMNS
    assert dim["item_id"].is_unique
    assert len(dim) == 2
    row = dim[dim["item_id"] == "FOODS_1_001"].iloc[0]
    assert row["category"] == "FOODS"
    assert row["subcategory"] == "FOODS_1"


# --------------------------------------------------------------------------- #
# Full pure chain (no network): wide -> cleaned contract
# --------------------------------------------------------------------------- #
def test_pure_chain_end_to_end():
    # 2 items in one store. FOODS_1_001 launches on d_2; HOBBIES_1_001 on d_1.
    wide = pd.DataFrame({
        "item_id": ["FOODS_1_001", "HOBBIES_1_001"],
        "store_id": ["CA_1", "CA_1"],
        "d_1": [0, 2],
        "d_2": [5, 0],
        "d_3": [1, 3],
    })
    calendar = build_calendar(pd.DataFrame({
        "date": ["2013-01-05", "2013-01-12", "2013-01-19"],  # 3 distinct weeks
        "wm_yr_wk": [11301, 11302, 11303],
    }))
    prices = pd.DataFrame({
        "store_id": ["CA_1"] * 5,
        "item_id": ["FOODS_1_001", "FOODS_1_001", "HOBBIES_1_001",
                    "HOBBIES_1_001", "HOBBIES_1_001"],
        "wm_yr_wk": [11302, 11303, 11301, 11302, 11303],
        "sell_price": [2.0, 2.0, 5.0, 5.0, 5.0],
    })
    static = wide[["item_id", "store_id"]].copy()
    static["dept_id"] = ["FOODS_1", "HOBBIES_1"]
    static["cat_id"] = ["FOODS", "HOBBIES"]
    static["state_id"] = "CA"

    long = melt_wide_sales(wide, ["d_1", "d_2", "d_3"])
    long = attach_calendar(long, calendar)
    long = trim_leading_zeros(long)
    long = long[long["qty"] > 0].reset_index(drop=True)
    long = join_prices(long, prices)
    long = add_revenue(long)
    long = long.merge(static, on=["item_id", "store_id"], how="left")
    cleaned = to_contract(long)

    # FOODS launches d_2 (qty 5) then d_3 (qty 1) -> 2 rows; leading d_1 zero dropped.
    # HOBBIES: d_1 (2), d_3 (3) positive; d_2 zero dropped by qty>0 -> 2 rows.
    assert len(cleaned) == 4
    assert set(cleaned["item_id"]) == {"FOODS_1_001", "HOBBIES_1_001"}
    # leading zero for FOODS on 2013-01-05 must be gone
    foods = cleaned[cleaned["item_id"] == "FOODS_1_001"]
    assert foods["date"].min() == pd.Timestamp("2013-01-12")
    # revenue check: FOODS d_2 qty5 * 2.0 = 10.0
    f2 = foods[foods["date"] == pd.Timestamp("2013-01-12")]
    assert f2["revenue"].iloc[0] == pytest.approx(10.0)
    assert cleaned[NON_NULL_COLUMNS].notna().all().all()
    assert float((cleaned["price"] == 0).mean()) == 0.0  # all positive rows priced


# --------------------------------------------------------------------------- #
# Opt-in real download (network) -- skipped unless RUN_M5_DOWNLOAD=1
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(
    os.environ.get("RUN_M5_DOWNLOAD") != "1",
    reason="network download; set RUN_M5_DOWNLOAD=1 to run",
)
def test_download_m5_smoke(tmp_path):
    from src.prepare_m5 import download_m5

    datasets_dir = download_m5(tmp_path)
    assert (datasets_dir / "calendar.csv").exists()
    assert (datasets_dir / "sell_prices.csv").exists()
