"""Tier B: brand x channel aggregate forecast + historical-share disaggregation.

Idea: for middle-tier SKUs (80-95% of revenue) an individual per-series
forecast is noisy - sparse data, batchy sales. We move up to the
(brand x channel) aggregate, where history is dense and seasonality is clear,
run a seasonal ensemble (AutoARIMA + AutoETS + SeasonalNaive) and take the
per-group winner by CV WAPE. The aggregate is then split back to SKUs via
``historical share = SKU_qty / brand_channel_qty`` over the last
``lookback_months`` months.

Result: SKU forecast = aggregate_pred x share; PI bounds scale proportionally.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS, SeasonalNaive, HistoricAverage
from statsforecast.utils import ConformalIntervals

warnings.filterwarnings("ignore")


def _wape(y: np.ndarray, yhat: np.ndarray) -> float:
    s = float(np.abs(y).sum())
    if s == 0:
        return float("inf")
    return float(np.abs(y - yhat).sum() / s)


def _aggregate_panel(panel: pd.DataFrame, static: pd.DataFrame, b_ids: list[str]) -> pd.DataFrame:
    """Roll the B-tier panel up to (brand, channel) monthly sums.

    channel is already in panel (from aggregate_to_monthly); only brand is
    pulled from static.
    """
    df = panel[panel["unique_id"].isin(b_ids)].merge(
        static[["unique_id", "brand"]], on="unique_id", how="left"
    )
    agg = df.groupby(["brand", "channel", "ds"], as_index=False)["y"].sum()
    agg["unique_id"] = agg["brand"].astype(str) + "::" + agg["channel"].astype(str)
    return agg[["unique_id", "ds", "y", "brand", "channel"]]


def _compute_shares(panel: pd.DataFrame, static: pd.DataFrame, b_ids: list[str], lookback: int = 12) -> pd.DataFrame:
    """SKU share within its (brand x channel) group over the last `lookback` months."""
    df = panel[panel["unique_id"].isin(b_ids)].merge(
        static[["unique_id", "brand"]], on="unique_id", how="left"
    )
    last = df["ds"].max()
    cutoff = last - pd.DateOffset(months=lookback) + pd.DateOffset(days=1)
    recent = df[df["ds"] >= cutoff]
    sku_qty = recent.groupby(["unique_id", "brand", "channel"], as_index=False)["y"].sum()
    group_total = sku_qty.groupby(["brand", "channel"])["y"].transform("sum")
    sku_qty["share"] = np.where(group_total > 0, sku_qty["y"] / group_total, 0.0)
    sku_qty["agg_id"] = sku_qty["brand"].astype(str) + "::" + sku_qty["channel"].astype(str)
    return sku_qty[["unique_id", "agg_id", "share"]]


def tier_b_forecast(
    panel: pd.DataFrame,
    static: pd.DataFrame,
    tiers: pd.DataFrame,
    horizon: int,
    season_length: int = 12,
    levels: list[int] | None = None,
    backtest_horizon: int = 6,
    lookback_months: int = 12,
    n_jobs: int = 6,
) -> pd.DataFrame:
    """Aggregate via (brand x channel), then back to SKU via historical share.

    Returns:
        DataFrame [unique_id, ds, pred, pred_lo_80, pred_hi_80, pred_lo_95, pred_hi_95].
    """
    b_ids = tiers.loc[tiers["tier"] == "B", "unique_id"].tolist()
    if not b_ids:
        return pd.DataFrame(columns=["unique_id", "ds", "pred", "pred_lo_80", "pred_hi_80", "pred_lo_95", "pred_hi_95"])

    if "brand" not in static.columns:
        raise KeyError("static_features missing 'brand' column - required for the Tier B aggregate")

    agg_panel = _aggregate_panel(panel, static, b_ids)
    shares = _compute_shares(panel, static, b_ids, lookback=lookback_months)

    if agg_panel.empty:
        return pd.DataFrame(columns=["unique_id", "ds", "pred", "pred_lo_80", "pred_hi_80", "pred_lo_95", "pred_hi_95"])

    conformal = ConformalIntervals(h=horizon, n_windows=2) if levels else None
    pi_kw = {"prediction_intervals": conformal} if conformal is not None else {}
    models = [
        AutoARIMA(season_length=season_length, **pi_kw),
        AutoETS(season_length=season_length, **pi_kw),
        SeasonalNaive(season_length=season_length, **pi_kw),
    ]
    sf = StatsForecast(
        models=models,
        freq="MS",
        fallback_model=HistoricAverage(),
        n_jobs=n_jobs,
        verbose=False,
    )
    Y_agg = agg_panel[["unique_id", "ds", "y"]]

    cv = sf.cross_validation(df=Y_agg, h=backtest_horizon, step_size=max(1, backtest_horizon // 2),
                              n_windows=2, level=[])
    if "unique_id" not in cv.columns:
        cv = cv.reset_index()
    model_names = [type(m).__name__ for m in models]
    winners = {}
    for agg_id, g in cv.groupby("unique_id"):
        y = g["y"].to_numpy()
        scores = {m: _wape(y, g[m].to_numpy()) for m in model_names if m in g.columns}
        winners[agg_id] = min(scores, key=scores.get) if scores else "AutoARIMA"
    print(f"  [tier-B] {len(winners)} aggregated (brand x channel) groups, winners by model:")
    win_counts = pd.Series(winners).value_counts()
    print(f"    {win_counts.to_dict()}")

    sf.fit(df=Y_agg)
    fc_agg = sf.predict(h=horizon, level=levels or [])
    if "unique_id" not in fc_agg.columns:
        fc_agg = fc_agg.reset_index()

    rows = []
    for _, r in fc_agg.iterrows():
        agg_id = r["unique_id"]
        winner = winners.get(agg_id, "AutoARIMA")
        rec = {"agg_id": agg_id, "ds": r["ds"], "pred": float(r[winner])}
        for lvl in (levels or []):
            for side in ("lo", "hi"):
                col = f"{winner}-{side}-{lvl}"
                if col in r.index:
                    rec[f"pred_{side}_{lvl}"] = float(r[col])
        rows.append(rec)
    fc_resolved = pd.DataFrame(rows)

    sku_fc = shares.merge(fc_resolved, on="agg_id", how="left")
    pred_cols = [c for c in fc_resolved.columns if c.startswith("pred")]
    for c in pred_cols:
        sku_fc[c] = sku_fc[c] * sku_fc["share"]
    return sku_fc[["unique_id", "ds"] + pred_cols].reset_index(drop=True)
