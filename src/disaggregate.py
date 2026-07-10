"""Disaggregate the monthly (item_id, channel) forecast down to client level.

Uses historical client shares (`client_shares.parquet`) over the last 12 months.
"""
from __future__ import annotations

import pandas as pd


def disaggregate_to_clients(
    forecast_df: pd.DataFrame,
    client_shares: pd.DataFrame,
    pred_cols: list[str],
) -> pd.DataFrame:
    """For each series (unique_id), split the forecast across clients by their shares."""
    shares = client_shares[["unique_id", "client", "share"]].copy()
    merged = forecast_df.merge(shares, on="unique_id", how="left")
    # If a series has no clients in shares (new, or no history in the window), keep as is.
    for col in pred_cols:
        merged[col] = merged[col] * merged["share"].fillna(1.0)
    # Series without client shares (new / no history in the window) get no client,
    # but we avoid leaving NaN in the output so downstream code does not trip.
    merged["client"] = merged["client"].fillna("(no client)")
    return merged[["unique_id", "client", "ds"] + pred_cols]
