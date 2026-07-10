"""Reconciliation.

Two approaches:

1) **top_down_rescale** (simple and practical) - the default.
   Forecast at the channel level with a dedicated model (TSB - best on aggregate bias),
   then rescale the per-SKU ensemble so that the channel sum in each month matches the
   channel-level TSB forecast. Per-SKU shape is preserved; channel totals come from the
   model best suited for the aggregate.

2) **mint_shrink** (full hierarchical; reserve) - via HierarchicalForecast.
   Requires forecasts at every hierarchy level; implemented, but slower and more fragile.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS, SeasonalNaive, HistoricAverage
from statsforecast.utils import ConformalIntervals

# Extra models with an explicit trend - catch the Mar->Apr seasonal jump.
# In the pool SeasonalNaive copies last year without trend and AutoARIMA is conservative,
# so we add the Theta family (level+trend extrapolation) and MSTL with an AutoARIMA trend.
try:
    from statsforecast.models import Theta  # noqa: F401
    _HAS_THETA = True
except ImportError:  # pragma: no cover
    _HAS_THETA = False

try:
    from statsforecast.models import OptimizedTheta  # noqa: F401
    _HAS_OPT_THETA = True
except ImportError:  # pragma: no cover
    _HAS_OPT_THETA = False

try:
    from statsforecast.models import DynamicOptimizedTheta  # noqa: F401
    _HAS_DYN_THETA = True
except ImportError:  # pragma: no cover
    _HAS_DYN_THETA = False

try:
    from statsforecast.models import MSTL  # noqa: F401
    _HAS_MSTL = True
except ImportError:  # pragma: no cover
    _HAS_MSTL = False

warnings.filterwarnings("ignore")


def identify_lumpy_giants(
    panel: pd.DataFrame,
    lookback: int = 12,
    vol_quantile: float = 0.90,
    spike_thr: float = 3.0,
    cv_thr: float = 1.2,
) -> set[str]:
    """Large SKUs with lumpy demand - their quarterly shipments dominate the channel
    aggregate and break channel bias-correction (a single big SKU can distort the whole
    channel). Criterion: top vol_quantile by volume AND (max/mean>spike OR cv>cv_thr).
    Such SKUs are excluded from the channel anchor + rescale and pass through with their
    own ensemble forecast."""
    if panel.empty:
        return set()
    last = panel[panel["ds"] >= panel["ds"].max() - pd.DateOffset(months=lookback)]
    g = last.groupby("unique_id")["y"].agg(["sum", "mean", "std", "max"])
    if g.empty:
        return set()
    g["cv"] = g["std"] / g["mean"].clip(lower=1)
    g["spike"] = g["max"] / g["mean"].clip(lower=1)
    big = g[g["sum"] >= g["sum"].quantile(vol_quantile)]
    lumpy = big[(big["spike"] > spike_thr) | (big["cv"] > cv_thr)]
    return set(lumpy.index)


def channel_totals_panel(panel: pd.DataFrame, static: pd.DataFrame,
                         exclude_ids: set[str] | None = None) -> pd.DataFrame:
    """Aggregate the monthly panel to the channel level. Returns a df with columns
    unique_id=channel, ds, y. exclude_ids - lumpy giants kept out of the aggregate."""
    if "channel" not in panel.columns:
        panel = panel.merge(static[["unique_id", "channel"]], on="unique_id", how="left")
    if exclude_ids:
        panel = panel[~panel["unique_id"].isin(exclude_ids)]
    chan = panel.groupby(["channel", "ds"], as_index=False)["y"].sum()
    chan = chan.rename(columns={"channel": "unique_id"})
    return chan[["unique_id", "ds", "y"]]


def _build_channel_models(season_length: int, pi_kw: dict) -> list:
    """Assemble the model pool for the channel-level forecast.

    Base set: AutoARIMA / AutoETS / SeasonalNaive.
    Trend-aware additions (if available in the installed statsforecast version):
    Theta, OptimizedTheta, DynamicOptimizedTheta - extrapolate trend via decomposition,
    better at catching the Mar->Apr jump (spring demand ramp).
    MSTL(trend_forecaster=AutoARIMA) - STL + ARIMA on the trend residual.
    """
    from statsforecast.models import Theta, OptimizedTheta, DynamicOptimizedTheta, MSTL  # local import after flag check

    models = [
        AutoARIMA(season_length=season_length, **pi_kw),
        AutoETS(season_length=season_length, **pi_kw),
        SeasonalNaive(season_length=season_length, **pi_kw),
    ]
    if _HAS_THETA:
        models.append(Theta(season_length=season_length, **pi_kw))
    if _HAS_OPT_THETA:
        models.append(OptimizedTheta(season_length=season_length, **pi_kw))
    if _HAS_DYN_THETA:
        models.append(DynamicOptimizedTheta(season_length=season_length, **pi_kw))
    if _HAS_MSTL:
        # MSTL: STL decomposition + AutoARIMA on the trend residual.
        # AutoARIMA in trend_forecaster without season_length (trend is already deseasonalized).
        models.append(MSTL(season_length=season_length, trend_forecaster=AutoARIMA(), **pi_kw))
    return models


def forecast_channels(
    panel: pd.DataFrame,
    static: pd.DataFrame,
    h: int,
    season_length: int = 12,
    levels: list[int] | None = None,
    mode: str = "winner",
    exclude_ids: set[str] | None = None,
    n_jobs: int = 6,
) -> pd.DataFrame:
    """Channel-level forecast.

    Channel data is dense and seasonal, so we use an extended pool:
      - AutoARIMA(season_length=12) - auto SARIMA with drift.
      - AutoETS(season_length=12) - ETS with automatic component selection.
      - SeasonalNaive(season_length=12) - copy of last year (no trend).
      - Theta / OptimizedTheta / DynamicOptimizedTheta (season_length=12) - trend
        extrapolation; critical for the Mar->Apr seasonal jump that
        SeasonalNaive ignores.
      - MSTL(season_length=12, trend_forecaster=AutoARIMA()) - STL + ARIMA on trend.

    The per-channel winner is chosen by 2-window CV WAPE. mode='top3_weighted'
    averages the top-3 models with 1/WAPE weights (alternative mode, not default).
    """
    chan_df = channel_totals_panel(panel, static, exclude_ids=exclude_ids)
    conformal = ConformalIntervals(h=h, n_windows=2) if levels else None
    pi_kw = {"prediction_intervals": conformal} if conformal is not None else {}

    models = _build_channel_models(season_length=season_length, pi_kw=pi_kw)
    model_names = [type(m).__name__ for m in models]
    print(f"  [channel-forecast] pool ({len(models)} models): {model_names}")

    sf = StatsForecast(
        models=models,
        freq="MS",
        fallback_model=HistoricAverage(),
        n_jobs=n_jobs,
        verbose=False,
    )

    # 2-window backtest to choose the per-channel winner.
    cv = sf.cross_validation(df=chan_df, h=h, step_size=max(1, h // 2), n_windows=2, level=[])
    if "unique_id" not in cv.columns:
        cv = cv.reset_index()

    # WAPE per channel x model - log all models, not just the winner.
    channel_scores: dict[str, dict[str, float]] = {}
    for chan, g in cv.groupby("unique_id"):
        y = g["y"].to_numpy()
        denom = max(np.abs(y).sum(), 1.0)
        scores = {
            m: float(np.abs(y - g[m].to_numpy()).sum() / denom)
            for m in model_names
            if m in g.columns
        }
        channel_scores[chan] = scores

    # Full per-channel/per-model WAPE table - diagnostics.
    print(f"  [channel-forecast] WAPE per channel/model:")
    for chan, scores in channel_scores.items():
        ranked = sorted(scores.items(), key=lambda kv: kv[1])
        formatted = " | ".join(f"{m}={w:.3f}" for m, w in ranked)
        print(f"    {chan}: {formatted}")

    winners = {
        chan: (min(scores, key=scores.get) if scores else "AutoARIMA")
        for chan, scores in channel_scores.items()
    }
    print(f"  [channel-forecast] winners: {winners}")

    # Bias-correction: channel models (especially SeasonalNaive/AutoARIMA) systematically
    # understate growth (spring ramp Mar->Apr) -> corrective factor from CV:
    # sum(y)/sum(pred) of the winner model. Via top_down_rescale this lifts Tier A.
    # UPWARD ONLY (clip [1.0,2.0]): the goal is to cut under-forecasting, not create new bias.
    # Downward correction from CV is risky - channel bias flips sign over time (a channel
    # over-forecast on CV but under-forecast in production made downward correction worse).
    channel_bias_ratio: dict[str, float] = {}
    for chan, g in cv.groupby("unique_id"):
        w = winners.get(chan, "AutoARIMA")
        y_sum = float(g["y"].sum())
        pred_sum = float(g[w].sum()) if w in g.columns else y_sum
        ratio = y_sum / pred_sum if pred_sum > 0 else 1.0
        channel_bias_ratio[chan] = float(np.clip(ratio, 1.0, 2.0))
    print(f"  [channel-forecast] bias-correction ratios: "
          f"{ {k: round(v, 3) for k, v in channel_bias_ratio.items()} }")

    if mode == "top3_weighted":
        # Top-3 models per channel, weights 1 / max(wape, eps).
        top3_per_chan: dict[str, list[tuple[str, float]]] = {}
        for chan, scores in channel_scores.items():
            ranked = sorted(scores.items(), key=lambda kv: kv[1])[:3]
            top3_per_chan[chan] = ranked
        print(f"  [channel-forecast] mode=top3_weighted, top3 per channel:")
        for chan, top3 in top3_per_chan.items():
            print(f"    {chan}: {[(m, round(w, 3)) for m, w in top3]}")

    sf.fit(df=chan_df)
    fc = sf.predict(h=h, level=levels or [])
    if "unique_id" not in fc.columns:
        fc = fc.reset_index()
    fc = fc.rename(columns={"unique_id": "channel"})

    rows = []
    for _, row in fc.iterrows():
        chan = row["channel"]
        if mode == "top3_weighted" and chan in channel_scores:
            ranked = sorted(channel_scores[chan].items(), key=lambda kv: kv[1])[:3]
            eps = 1e-3
            weights = np.array([1.0 / max(w, eps) for _, w in ranked])
            weights = weights / weights.sum()
            preds = np.array([row[m] for m, _ in ranked])
            point = float((preds * weights).sum())
            rec = {"channel": chan, "ds": row["ds"], "channel_pred": point}
            for lvl in (levels or []):
                lo_vals = np.array(
                    [row.get(f"{m}-lo-{lvl}", row[m]) for m, _ in ranked]
                )
                hi_vals = np.array(
                    [row.get(f"{m}-hi-{lvl}", row[m]) for m, _ in ranked]
                )
                rec[f"channel_lo_{lvl}"] = float((lo_vals * weights).sum())
                rec[f"channel_hi_{lvl}"] = float((hi_vals * weights).sum())
            rows.append(rec)
        else:
            winner = winners.get(chan, "AutoARIMA")
            ratio = channel_bias_ratio.get(chan, 1.0)
            rec = {"channel": chan, "ds": row["ds"], "channel_pred": row[winner] * ratio}
            for lvl in (levels or []):
                lo, hi = f"{winner}-lo-{lvl}", f"{winner}-hi-{lvl}"
                if lo in row.index:
                    rec[f"channel_lo_{lvl}"] = row[lo] * ratio
                    rec[f"channel_hi_{lvl}"] = row[hi] * ratio
            rows.append(rec)
    return pd.DataFrame(rows)


def top_down_rescale(
    bottom_fc: pd.DataFrame,
    static: pd.DataFrame,
    channel_fc: pd.DataFrame,
    pred_col: str = "ensemble",
    levels: list[int] | None = None,
    exclude_ids: set[str] | None = None,
) -> pd.DataFrame:
    """For each (ds, channel) find a multiplier k = channel_pred / sum(bottom_pred),
    and scale the bottom predictions and PI bounds by it.

    exclude_ids (lumpy giants) pass through: their ensemble forecast is not rescaled
    (they are also excluded from the channel anchor), otherwise their lumpy volume would
    distort k for regular SKUs."""
    passthrough = None
    if exclude_ids:
        mask = bottom_fc["unique_id"].isin(exclude_ids)
        passthrough = bottom_fc[mask].copy()
        bottom_fc = bottom_fc[~mask].copy()
    df = bottom_fc.merge(static[["unique_id", "channel"]], on="unique_id", how="left")
    totals = df.groupby(["channel", "ds"], as_index=False)[pred_col].sum().rename(
        columns={pred_col: "_bottom_sum"}
    )
    df = df.merge(totals, on=["channel", "ds"], how="left")
    df = df.merge(channel_fc[["channel", "ds", "channel_pred"]], on=["channel", "ds"], how="left")
    # Require at least ~1 unit in the channel before rescaling, and clip the
    # multiplier: a near-zero bottom_sum (channel of all-intermittent SKUs with
    # Croston~0) must not blow forecasts up into procurement-breaking numbers.
    df["_k"] = np.where(df["_bottom_sum"] > 1.0, df["channel_pred"] / df["_bottom_sum"], 1.0)
    # If the channel forecast is 0 (all channels fully dead - not our case), keep bottom.
    df["_k"] = df["_k"].replace([np.inf, -np.inf], 1.0).fillna(1.0).clip(0.1, 5.0)

    df[pred_col] = df[pred_col] * df["_k"]
    if levels:
        for lvl in levels:
            for side in ("lo", "hi"):
                col = f"{pred_col}-{side}-{lvl}"
                if col in df.columns:
                    df[col] = df[col] * df["_k"]
    df = df.drop(columns=["_bottom_sum", "_k", "channel_pred", "channel"])
    if passthrough is not None and not passthrough.empty:
        df = pd.concat([df, passthrough], ignore_index=True)
    return df


def build_hierarchy(panel: pd.DataFrame, static: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """[full MinT] Prepare a hierarchical df via hierarchicalforecast.utils.aggregate."""
    from hierarchicalforecast.utils import aggregate as hf_aggregate
    df = panel.merge(static[["unique_id", "item_id", "channel"]], on="unique_id", how="left")
    df = df[["channel", "item_id", "ds", "y"]].copy()
    spec = [["channel"], ["channel", "item_id"]]
    Y_df, S_df, tags = hf_aggregate(df, spec)
    return Y_df, S_df, tags
