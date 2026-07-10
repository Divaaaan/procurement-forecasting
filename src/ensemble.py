"""Ensemble: weighted combination of forecasts by backtest WAPE.

For each series we compute each model's WAPE on CV, weights proportional to
1 / (WAPE + eps), normalized to sum 1. These weights are applied to the point
forecasts and to the PI bounds.

Preferably done per (item_id, channel) - different series have different best
ensembles. If a model forecasts a series very poorly on CV, its weight is near
zero, which automatically filters out bad choices.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


EPS = 1e-3


def _wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    s = np.abs(y_true).sum()
    if s == 0:
        return float("inf")
    return float(np.abs(y_true - y_pred).sum() / s)


def compute_weights(
    cv_df: pd.DataFrame,
    model_cols: list[str],
    mode: str = "weighted",
    classes_df: pd.DataFrame | None = None,
    static_df: pd.DataFrame | None = None,
    floor_wape: float = EPS,
    top_k: int | None = 3,
) -> pd.DataFrame:
    """Per-series weights from CV.

    mode:
      * 'weighted' - inverse-WAPE across the top_k best models (baseline ensemble)
      * 'winner'   - single winner per series (top_k=1, weight=1.0)
      * 'class'    - per Syntetos-Boylan class: best model by the class median WAPE
      * 'channel_class' - per (channel, class): best model by class median WAPE in the
                         channel; requires static_df with a 'channel' column
      * 'channel'  - per channel: best model by aggregate WAPE in the channel
    """
    if mode == "channel_class":
        assert classes_df is not None and static_df is not None, \
            "mode='channel_class' requires classes_df and static_df"
        rows_ps = []
        for uid, grp in cv_df.groupby("unique_id", sort=False):
            y = grp["y"].to_numpy()
            for m in model_cols:
                rows_ps.append({"unique_id": uid, "model": m, "wape": _wape(y, grp[m].to_numpy())})
        per_series = (
            pd.DataFrame(rows_ps)
            .merge(classes_df[["unique_id", "class"]], on="unique_id")
            .merge(static_df[["unique_id", "channel"]], on="unique_id")
        )
        winners = (
            per_series.replace([np.inf, -np.inf], np.nan).dropna(subset=["wape"])
            .groupby(["channel", "class", "model"])["wape"].median().reset_index()
            .sort_values(["channel", "class", "wape"])
            .groupby(["channel", "class"], as_index=False).first()
        )
        print(f"  [channel_class-mode] winners:\n{winners.to_string(index=False)}")
        key = static_df.merge(classes_df[["unique_id", "class"]], on="unique_id")[
            ["unique_id", "channel", "class"]
        ]
        out = key.merge(winners[["channel", "class", "model"]], on=["channel", "class"], how="left")
        out["weight"] = 1.0

        # Fallback: series without a winner in (channel, class) get a weighted top-3
        # by their own WAPE. Otherwise apply_weights defaults to uniform over all
        # models and drags the ensemble toward HistoricAverage/SeasonalNaive.
        missing = out[out["model"].isna()]["unique_id"].unique().tolist()
        if missing:
            fallback_rows = []
            for uid in missing:
                grp = cv_df[cv_df["unique_id"] == uid]
                if grp.empty:
                    continue
                y = grp["y"].to_numpy()
                errs = {m: _wape(y, grp[m].to_numpy()) for m in model_cols}
                errs_s = pd.Series(errs).replace([np.inf, -np.inf], np.nan).dropna()
                if errs_s.empty:
                    continue
                top3 = errs_s.nsmallest(min(3, len(errs_s)))
                inv = 1.0 / top3.clip(lower=floor_wape)
                w = inv / inv.sum()
                for m, wv in w.items():
                    fallback_rows.append({"unique_id": uid, "model": m, "weight": float(wv)})
            print(f"  [channel_class fallback] {len(missing)} series without winner -> "
                  f"weighted top-3 ({len(fallback_rows)} rows)")
            if fallback_rows:
                out = out[~out["unique_id"].isin(missing)]
                out = pd.concat([out, pd.DataFrame(fallback_rows)], ignore_index=True)
        return out[["unique_id", "model", "weight"]]

    if mode == "channel":
        assert static_df is not None, "mode='channel' requires static_df"
        tmp = cv_df.merge(static_df[["unique_id", "channel"]], on="unique_id")
        winners_chan = {}
        for chan, grp in tmp.groupby("channel"):
            y = grp["y"].to_numpy()
            scores = {m: _wape(y, grp[m].to_numpy()) for m in model_cols}
            best = min(scores, key=scores.get)
            winners_chan[chan] = best
        print(f"  [channel-mode] winners: {winners_chan}")
        out = static_df[["unique_id", "channel"]].copy()
        out["model"] = out["channel"].map(winners_chan)
        out["weight"] = 1.0
        return out[["unique_id", "model", "weight"]]

    if mode == "class":
        assert classes_df is not None, "mode='class' requires classes_df"
        # Compute WAPE per (series, model), then median per (class, model)
        rows_ps = []
        for uid, grp in cv_df.groupby("unique_id", sort=False):
            y = grp["y"].to_numpy()
            for m in model_cols:
                rows_ps.append({"unique_id": uid, "model": m, "wape": _wape(y, grp[m].to_numpy())})
        per_series = pd.DataFrame(rows_ps).merge(classes_df[["unique_id", "class"]], on="unique_id")
        class_winner = (
            per_series.replace([np.inf, -np.inf], np.nan)
            .dropna(subset=["wape"])
            .groupby(["class", "model"])["wape"]
            .median()
            .reset_index()
            .sort_values(["class", "wape"])
            .groupby("class", as_index=False)
            .first()
            .set_index("class")["model"]
            .to_dict()
        )
        print(f"  [class-mode] winners: {class_winner}")
        out = classes_df[["unique_id", "class"]].copy()
        out["model"] = out["class"].map(class_winner)
        out["weight"] = 1.0
        return out[["unique_id", "model", "weight"]]

    rows = []
    for uid, grp in cv_df.groupby("unique_id", sort=False):
        y_true = grp["y"].to_numpy()
        errs = {m: _wape(y_true, grp[m].to_numpy()) for m in model_cols}
        errs_series = pd.Series(errs).replace([np.inf, -np.inf], np.nan).dropna()
        if errs_series.empty:
            continue
        if mode == "winner":
            best = errs_series.idxmin()
            rows.append({"unique_id": uid, "model": best, "weight": 1.0})
            continue
        k = top_k if top_k is not None else len(errs_series)
        errs_top = errs_series.nsmallest(k)
        inv = 1.0 / (errs_top.clip(lower=floor_wape))
        w = inv / inv.sum()
        for m, v in w.items():
            rows.append({"unique_id": uid, "model": m, "weight": v})
    return pd.DataFrame(rows)


def apply_weights(
    forecast_df: pd.DataFrame,
    weights: pd.DataFrame,
    model_cols: list[str],
    levels: list[int] | None = None,
) -> pd.DataFrame:
    """Combine model forecasts with weights into a single `ensemble` column + PI."""
    w_pivot = weights.pivot(index="unique_id", columns="model", values="weight").fillna(0.0)
    w_pivot = w_pivot.reindex(columns=model_cols, fill_value=0.0)

    out = forecast_df[["unique_id", "ds"]].copy()
    point = forecast_df.set_index("unique_id")[model_cols]
    # align weights to each unique_id in forecast_df
    w_aligned = w_pivot.reindex(point.index).fillna(1.0 / len(model_cols))
    # Mask models that produced no forecast for a series (e.g. ML skips a series
    # with 18-23mo history, below its lag-24): zero that model's weight and
    # renormalise across the rest, so a missing model can't poison the ensemble
    # with NaN (NaN x weight -> NaN, which clip(lower=0) wouldn't fix downstream).
    pv = point.to_numpy(dtype=float)
    wv = w_aligned.to_numpy(dtype=float)
    avail = ~np.isnan(pv)
    wv = np.where(avail, wv, 0.0)
    wsum = wv.sum(axis=1, keepdims=True)
    wv = np.divide(wv, wsum, out=np.zeros_like(wv), where=wsum > 0)
    out["ensemble"] = (np.where(avail, pv, 0.0) * wv).sum(axis=1)

    # PI bounds - weighted sum of each model's corresponding columns
    if levels:
        for lvl in levels:
            for side in ("lo", "hi"):
                cols = [f"{m}-{side}-{lvl}" for m in model_cols if f"{m}-{side}-{lvl}" in forecast_df.columns]
                if not cols:
                    continue
                model_names = [c.rsplit(f"-{side}-", 1)[0] for c in cols]
                w_sub = w_pivot.reindex(point.index).reindex(columns=model_names).fillna(0.0)
                # normalize weights over the available models
                row_sum = w_sub.sum(axis=1).replace(0, np.nan)
                w_norm = w_sub.div(row_sum, axis=0).fillna(1.0 / len(cols))
                vals = forecast_df.set_index("unique_id")[cols].reindex(point.index).values
                out[f"ensemble-{side}-{lvl}"] = (vals * w_norm.values).sum(axis=1)

    # Clip to >=0 for point and PI lower
    out["ensemble"] = out["ensemble"].clip(lower=0)
    for c in out.columns:
        if c.startswith("ensemble-lo-"):
            out[c] = out[c].clip(lower=0)

    return out.reset_index(drop=True)
