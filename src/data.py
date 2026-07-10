"""Load cleaned transactions.

`cleaned.parquet` is the single source of truth: an aggregate over
(date, item_id, channel, client, region, price) with summed qty/revenue.
It is expected at data/processed/cleaned.parquet.

An optional product dimension (item_id -> brand/category/subcategory/item_name)
can be supplied as data/processed/product_dim.parquet. If absent, the pipeline
degrades gracefully: no product attributes are attached and downstream merges
tolerate the missing columns.
"""
from __future__ import annotations

import pandas as pd

from src.utils import load_config, processed_path


REQUIRED_COLS = ["date", "item_id", "channel", "client", "region", "price", "qty"]
PRODUCT_DIM_COLS = ["brand", "category", "subcategory", "item_name"]


def _load_product_dim(cfg: dict) -> pd.DataFrame:
    """Optional product dimension: item_id -> brand/category/subcategory/item_name.

    Read from data/processed/product_dim.parquet if present; otherwise return an
    empty frame so downstream merges simply attach no product attributes.
    """
    cache = processed_path("product_dim.parquet", cfg)
    if cache.exists():
        dim = pd.read_parquet(cache)
        if "item_id" in dim.columns:
            dim["item_id"] = dim["item_id"].astype(str).str.strip()
        return dim
    return pd.DataFrame(columns=["item_id"] + PRODUCT_DIM_COLS)


def load_cleaned(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    local = processed_path("cleaned.parquet", cfg)

    if not local.exists():
        raise FileNotFoundError(
            f"cleaned.parquet not found at {local}. "
            "Build it first (e.g. via src/prepare_m5.py) or place it in data/processed/."
        )
    df = pd.read_parquet(local)

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"cleaned.parquet is missing columns: {missing}")

    df["date"] = pd.to_datetime(df["date"])
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce").fillna(0)
    df["item_id"] = df["item_id"].astype(str).str.strip()
    df["channel"] = df["channel"].astype(str).str.strip()

    if not all(c in df.columns for c in PRODUCT_DIM_COLS):
        dim = _load_product_dim(cfg)
        if not dim.empty and "item_id" in dim.columns:
            merge_cols = [c for c in PRODUCT_DIM_COLS if c in dim.columns]
            df = df.merge(dim[["item_id"] + merge_cols], on="item_id", how="left")
            for c in merge_cols:
                df[c] = df[c].fillna("Unknown")

    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = load_cleaned()
    print(f"rows: {len(df):,}")
    print(f"date range: {df['date'].min().date()} - {df['date'].max().date()}")
    print(f"unique SKU: {df['item_id'].nunique()}")
    print(f"unique channels: {df['channel'].nunique()}")
    print(f"unique (SKU, channel): {df.groupby(['item_id', 'channel']).ngroups}")
    print(f"unique (SKU, channel, client): {df.groupby(['item_id', 'channel', 'client']).ngroups}")
