"""Adapt the public M5 (Walmart) dataset to the pipeline's input contract.

This module downloads the M5 forecasting-accuracy dataset, slices it to the
California subset (stores CA_1..CA_4, 3,049 items), reshapes the wide daily
sales matrix to long transaction rows, trims each series' leading zeros, joins
weekly sell prices, and writes the pipeline inputs:

    data/processed/cleaned.parquet     transaction-level, monthly-aggregatable
    data/processed/product_dim.parquet unique product dimensions

Run end-to-end:

    python -m src.prepare_m5
    python src/prepare_m5.py

Output contract (cleaned.parquet):
    date, item_id, channel, client, region, qty, revenue, price,
    item_name, brand, category, subcategory

M5 -> contract mapping (M5 carries no richer product dims, so several fields
alias the M5 hierarchy):
    item_id  = M5 item_id      (e.g. FOODS_1_001)
    channel  = dept_id         (FOODS_1..3, HOBBIES_1..2, HOUSEHOLD_1..2)
    client   = store_id        (CA_1..CA_4)
    region   = state_id        ("CA")
    category = cat_id          brand = cat_id
    subcategory = dept_id      item_name = item_id
    qty      = units sold      price = weekly sell price
    revenue  = qty * price

Data source & license:
    M5 Forecasting - Accuracy competition (Kaggle, 2020). Dataset (C) Walmart,
    distributed for research via the M5 competition. Downloaded here through a
    public Nixtla mirror. Cite: Makridakis, S., Spiliotis, E., & Assimakopoulos,
    V. (2022). "The M5 competition: Background, organization, and
    implementation." International Journal of Forecasting, 38(4), 1325-1336.
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATASETS_DIR = RAW_DIR / "m5" / "datasets"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

STATE = "CA"

# Public mirrors of the M5 zip (used by the fallback downloader). The Kaggle
# competition files require authentication; the Nixtla mirror is open.
M5_ZIP_MIRRORS = (
    "https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip",
    "https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip",
)

# Wide sales sources: train holds d_1..d_1941, test holds the final d_1942..d_1969.
SALES_FILES = ("sales_train_evaluation.csv", "sales_test_evaluation.csv")
ID_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]

CLEANED_COLUMNS = [
    "date", "item_id", "channel", "client", "region",
    "qty", "revenue", "price",
    "item_name", "brand", "category", "subcategory",
]
PRODUCT_DIM_COLUMNS = ["item_id", "item_name", "brand", "category", "subcategory"]

# Columns that must never contain nulls in the emitted table.
NON_NULL_COLUMNS = ["date", "item_id", "channel", "client", "qty"]


# --------------------------------------------------------------------------- #
# Data acquisition (network; not exercised by unit tests)
# --------------------------------------------------------------------------- #
def download_m5(raw_dir: Path = RAW_DIR) -> Path:
    """Download and decompress the M5 dataset, returning the datasets directory.

    Prefers the Nixtla ``datasetsforecast`` package; on any failure (missing
    package, network/mirror error) falls back to a direct zip download from a
    public mirror. Both paths are idempotent: existing files are reused.
    """
    datasets_dir = raw_dir / "m5" / "datasets"
    if _datasets_present(datasets_dir):
        return datasets_dir

    try:
        from datasetsforecast.m5 import M5

        M5.download(str(raw_dir))
    except Exception as exc:  # noqa: BLE001 - fall back on any acquisition error
        print(f"[prepare_m5] datasetsforecast download failed ({exc}); "
              f"using direct mirror.", file=sys.stderr)
        _download_zip_fallback(datasets_dir)

    if not _datasets_present(datasets_dir):
        raise RuntimeError(
            f"M5 CSVs not found under {datasets_dir} after download."
        )
    return datasets_dir


def _datasets_present(datasets_dir: Path) -> bool:
    needed = ["calendar.csv", "sell_prices.csv", *SALES_FILES]
    return all((datasets_dir / f).exists() for f in needed)


def _download_zip_fallback(datasets_dir: Path) -> None:
    """Download m5.zip from a public mirror and extract the CSVs."""
    import requests

    datasets_dir.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for url in M5_ZIP_MIRRORS:
        try:
            resp = requests.get(url, timeout=120)
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                zf.extractall(datasets_dir)
            return
        except Exception as exc:  # noqa: BLE001 - try next mirror
            last_err = exc
            print(f"[prepare_m5] mirror {url} failed ({exc}).", file=sys.stderr)
    raise RuntimeError(f"All M5 mirrors failed; last error: {last_err}")


# --------------------------------------------------------------------------- #
# Pure transforms (unit-tested on synthetic frames; no network)
# --------------------------------------------------------------------------- #
def build_calendar(calendar_raw: pd.DataFrame) -> pd.DataFrame:
    """Return calendar as ``[d, date, wm_yr_wk]``.

    M5 ``calendar.csv`` has no explicit day key; ``d_1`` is the first row,
    ``d_2`` the second, and so on. Row order defines the mapping.
    """
    n = len(calendar_raw)
    d = pd.Series(np.arange(1, n + 1), index=calendar_raw.index).astype(str)
    out = pd.DataFrame({
        "d": ("d_" + d).to_numpy(),
        "date": pd.to_datetime(calendar_raw["date"].to_numpy()),
        "wm_yr_wk": calendar_raw["wm_yr_wk"].to_numpy(),
    })
    return out


def melt_wide_sales(wide: pd.DataFrame, day_cols: list[str]) -> pd.DataFrame:
    """Reshape one store's wide daily matrix to long ``[item_id, store_id, d, qty]``."""
    long = wide.melt(
        id_vars=["item_id", "store_id"],
        value_vars=day_cols,
        var_name="d",
        value_name="qty",
    )
    long["qty"] = long["qty"].astype("float32")
    return long


def attach_calendar(long: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Join calendar to map each ``d`` to a ``date`` and ``wm_yr_wk``."""
    return long.merge(calendar, on="d", how="left")


def trim_leading_zeros(
    long: pd.DataFrame,
    group_cols: tuple[str, ...] = ("item_id", "store_id"),
    order_col: str = "date",
    qty_col: str = "qty",
) -> pd.DataFrame:
    """Drop rows strictly before each group's first positive sale.

    M5 items launch mid-history; the leading zeros are not genuine demand and
    would distort downstream intermittency classification. Interior zeros (after
    the first sale) are preserved. Implemented as a cumulative-max of
    ``qty > 0`` within each group, ordered by ``order_col``.
    """
    ordered = long.sort_values([*group_cols, order_col], kind="mergesort")
    positive = ordered[qty_col].gt(0)
    active = positive.groupby(
        [ordered[c] for c in group_cols], sort=False
    ).transform("cummax")
    return ordered[active].reset_index(drop=True)


def join_prices(long: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Left-join weekly sell prices on ``(store_id, item_id, wm_yr_wk)``.

    Adds a ``price`` column; rows without a listed price get NaN (resolved by
    :func:`add_revenue`). A left join keeps every sales row.
    """
    priced = long.merge(
        prices[["store_id", "item_id", "wm_yr_wk", "sell_price"]],
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left",
    )
    priced = priced.rename(columns={"sell_price": "price"})
    return priced


def add_revenue(long: pd.DataFrame) -> pd.DataFrame:
    """Fill missing prices with 0 and compute ``revenue = qty * price``."""
    out = long.copy()
    out["price"] = out["price"].astype("float64").fillna(0.0)
    out["qty"] = out["qty"].astype("float64")
    out["revenue"] = out["qty"] * out["price"]
    return out


def to_contract(long: pd.DataFrame) -> pd.DataFrame:
    """Map the enriched long frame to the pipeline's cleaned contract.

    Expects columns: ``date, item_id, store_id, qty, price, revenue,
    dept_id, cat_id, state_id``.
    """
    item_id = long["item_id"].astype(str)
    dept_id = long["dept_id"].astype(str)
    cat_id = long["cat_id"].astype(str)
    out = pd.DataFrame({
        "date": pd.to_datetime(long["date"].to_numpy()),
        "item_id": item_id.to_numpy(),
        "channel": dept_id.to_numpy(),
        "client": long["store_id"].astype(str).to_numpy(),
        "region": long["state_id"].astype(str).to_numpy(),
        "qty": long["qty"].astype("float64").to_numpy(),
        "revenue": long["revenue"].astype("float64").to_numpy(),
        "price": long["price"].astype("float64").to_numpy(),
        "item_name": item_id.to_numpy(),   # M5 has no product name
        "brand": cat_id.to_numpy(),        # M5 has no brand
        "category": cat_id.to_numpy(),
        "subcategory": dept_id.to_numpy(),
    })
    return out[CLEANED_COLUMNS]


def build_product_dim(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Unique ``(item_id, item_name, brand, category, subcategory)`` rows."""
    dim = (
        cleaned[PRODUCT_DIM_COLUMNS]
        .drop_duplicates(subset=["item_id"], keep="first")
        .sort_values("item_id", kind="mergesort")
        .reset_index(drop=True)
    )
    return dim


# --------------------------------------------------------------------------- #
# Raw CSV loading (subset to CA as early as possible for memory)
# --------------------------------------------------------------------------- #
def _read_ca_sales(path: Path) -> pd.DataFrame:
    """Read a wide sales CSV, keeping only CA rows. Day cols read as int16."""
    header = pd.read_csv(path, nrows=0).columns
    day_cols = [c for c in header if c.startswith("d_")]
    dtype = {c: "int16" for c in day_cols}
    dtype.update({c: "string" for c in ID_COLS})
    frame = pd.read_csv(path, dtype=dtype)
    return frame[frame["state_id"] == STATE].reset_index(drop=True)


def _load_wide_ca(datasets_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """Merge train+test wide CA matrices; return (wide, day_cols)."""
    train = _read_ca_sales(datasets_dir / "sales_train_evaluation.csv")
    test = _read_ca_sales(datasets_dir / "sales_test_evaluation.csv")
    wide = train.merge(test, on=ID_COLS, how="left")
    day_cols = [c for c in wide.columns if c.startswith("d_")]
    return wide, day_cols


def _load_calendar(datasets_dir: Path) -> pd.DataFrame:
    raw = pd.read_csv(
        datasets_dir / "calendar.csv",
        usecols=["date", "wm_yr_wk"],
        parse_dates=["date"],
    )
    return build_calendar(raw)


def _load_ca_prices(datasets_dir: Path) -> pd.DataFrame:
    prices = pd.read_csv(
        datasets_dir / "sell_prices.csv",
        dtype={"store_id": "string", "item_id": "string",
               "wm_yr_wk": "int32", "sell_price": "float64"},
    )
    return prices[prices["store_id"].str.startswith(STATE)].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def build_cleaned(datasets_dir: Path = DATASETS_DIR) -> pd.DataFrame:
    """Build the cleaned CA transaction table from raw M5 CSVs.

    Melts per store to bound peak memory (one store is 3,049 items x 1,969
    days), trims leading zeros, drops non-positive rows, then joins prices and
    product dimensions on the reduced frame.
    """
    calendar = _load_calendar(datasets_dir)
    wide, day_cols = _load_wide_ca(datasets_dir)
    static = wide[ID_COLS].drop_duplicates(["item_id", "store_id"]).reset_index(drop=True)

    parts: list[pd.DataFrame] = []
    for store_id in sorted(wide["store_id"].unique()):
        store_wide = wide.loc[wide["store_id"] == store_id, ["item_id", "store_id"] + day_cols]
        long = melt_wide_sales(store_wide, day_cols)
        long = attach_calendar(long, calendar)
        long = trim_leading_zeros(long)
        long = long[long["qty"] > 0].reset_index(drop=True)  # keep positive-demand rows
        parts.append(long)

    long = pd.concat(parts, ignore_index=True)
    long = join_prices(long, _load_ca_prices(datasets_dir))
    long = add_revenue(long)
    long = long.merge(
        static[["item_id", "store_id", "dept_id", "cat_id", "state_id"]],
        on=["item_id", "store_id"], how="left",
    )
    return to_contract(long)


def run(datasets_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full pipeline: download -> build -> write parquet -> summary."""
    datasets_dir = datasets_dir or download_m5()
    cleaned = build_cleaned(datasets_dir)
    product_dim = build_product_dim(cleaned)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_path = PROCESSED_DIR / "cleaned.parquet"
    dim_path = PROCESSED_DIR / "product_dim.parquet"
    cleaned.to_parquet(cleaned_path, index=False)
    product_dim.to_parquet(dim_path, index=False)

    _print_summary(cleaned, product_dim, cleaned_path, dim_path)
    return cleaned, product_dim


def _print_summary(
    cleaned: pd.DataFrame,
    product_dim: pd.DataFrame,
    cleaned_path: Path,
    dim_path: Path,
) -> None:
    months = cleaned["date"].dt.to_period("M")
    months_per_item = months.groupby(cleaned["item_id"]).nunique()
    zero_price_share = float((cleaned["price"] == 0).mean())

    print("=" * 60)
    print("M5 (California) -> cleaned.parquet")
    print("=" * 60)
    print(f"rows                     : {len(cleaned):,}")
    print(f"unique item_id           : {cleaned['item_id'].nunique():,}")
    print(f"item_id with >=18 months : {(months_per_item >= 18).sum():,}")
    print(f"unique (item_id, client) : {cleaned.groupby(['item_id', 'client']).ngroups:,}")
    print(f"date range               : {cleaned['date'].min().date()} .. {cleaned['date'].max().date()}")
    print(f"total qty                : {cleaned['qty'].sum():,.0f}")
    print(f"total revenue            : {cleaned['revenue'].sum():,.2f}")
    print(f"zero-price row share     : {zero_price_share:.6f}")
    print("channel (dept_id) counts :")
    for name, cnt in cleaned["channel"].value_counts().items():
        print(f"    {name:<14} {cnt:>10,}")
    print(f"product_dim rows         : {len(product_dim):,}")
    print(f"written                  : {cleaned_path}")
    print(f"                           {dim_path}")


if __name__ == "__main__":
    run()
