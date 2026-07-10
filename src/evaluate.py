"""Forecast quality metrics: per-series, per-channel, global, PI coverage."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    s = np.abs(y_true).sum()
    return float("inf") if s == 0 else float(np.abs(y_true - y_pred).sum() / s)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    m = denom > 0
    if not m.any():
        return 0.0
    return float((200 * np.abs(y_true[m] - y_pred[m]) / denom[m]).mean())


def bias_pct(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float).sum()
    y_pred = np.asarray(y_pred, dtype=float).sum()
    return float("nan") if y_true == 0 else float(100 * (y_pred - y_true) / y_true)


def pi_coverage(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    inside = (y_true >= lo) & (y_true <= hi)
    return float(inside.mean())


def evaluate_point(
    cv_df: pd.DataFrame,
    pred_col: str,
    static: pd.DataFrame | None = None,
) -> dict:
    res = {}
    per_series = (
        cv_df.groupby("unique_id")
        .apply(lambda g: pd.Series({
            "wape": wape(g["y"].to_numpy(), g[pred_col].to_numpy()),
            "smape": smape(g["y"].to_numpy(), g[pred_col].to_numpy()),
            "bias_pct": bias_pct(g["y"].to_numpy(), g[pred_col].to_numpy()),
        }))
        .reset_index()
    )
    res["per_series"] = per_series
    res["median_wape"] = float(per_series["wape"].replace([np.inf, -np.inf], np.nan).median())
    res["median_smape"] = float(per_series["smape"].median())

    # aggregate
    agg = cv_df.groupby("cutoff").apply(
        lambda g: pd.Series({"y": g["y"].sum(), "pred": g[pred_col].sum()})
    )
    agg["bias_pct"] = 100 * (agg["pred"] - agg["y"]) / agg["y"].replace(0, np.nan)
    res["aggregate_bias_median_abs"] = float(agg["bias_pct"].abs().median())

    if static is not None and "channel" in static.columns:
        tmp = cv_df.merge(static[["unique_id", "channel"]], on="unique_id")
        per_chan = tmp.groupby(["channel", "cutoff"]).apply(
            lambda g: pd.Series({
                "y": g["y"].sum(),
                "pred": g[pred_col].sum(),
            })
        ).reset_index()
        per_chan["bias_pct"] = 100 * (per_chan["pred"] - per_chan["y"]) / per_chan["y"].replace(0, np.nan)
        res["per_channel_bias"] = (
            per_chan.groupby("channel")["bias_pct"].agg(
                lambda s: s.abs().median()
            ).round(1).to_dict()
        )
    return res


def evaluate_pi(cv_df: pd.DataFrame, pred_col: str, levels: list[int]) -> dict:
    out = {}
    for lvl in levels:
        lo_col = f"{pred_col}-lo-{lvl}"
        hi_col = f"{pred_col}-hi-{lvl}"
        if lo_col not in cv_df.columns or hi_col not in cv_df.columns:
            continue
        cov = pi_coverage(cv_df["y"], cv_df[lo_col], cv_df[hi_col])
        out[f"coverage_{lvl}"] = round(cov, 3)
    return out


# --- Scaled / probabilistic metrics (M5-style: RMSSE + WSPL) ----------------
# WAPE/sMAPE/MASE are median-biased on intermittent demand (they reward forecasts
# near zero and divide by ~0). RMSSE (squared, scale-free, optimized for the mean)
# and WSPL (weighted scaled pinball, M5 Uncertainty) are the canonical metrics for
# lumpy demand and for scoring upper quantiles used in procurement.

def _scale_denoms(y_train: np.ndarray, season: int) -> tuple[float, float]:
    """In-sample naive scale from a series' training history: (mae_scale, mse_scale).

    Seasonal-naive difference (lag=season; fallback lag=1 if history is short).
    mae_scale is the MASE/pinball denominator, mse_scale the RMSSE denominator.
    Computed on train data before the forecast origin (M5).
    """
    y = np.asarray(y_train, dtype=float)
    s = season if (season >= 1 and len(y) > season) else 1
    if len(y) <= s:
        return float("nan"), float("nan")
    d = y[s:] - y[:-s]
    if d.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(np.abs(d))), float(np.mean(d ** 2))


def insample_scales(panel: pd.DataFrame, cv_df: pd.DataFrame, season: int = 12) -> pd.DataFrame:
    """Per-series scales (mae/mse) from history strictly before the first CV cutoff,
    plus a series weight (total train volume - a revenue proxy for WSPL).

    Returns DataFrame[unique_id, scale_mae, scale_mse, weight].
    """
    first_cutoff = cv_df.groupby("unique_id")["cutoff"].min()
    rows = []
    for uid, g in panel.groupby("unique_id"):
        co = first_cutoff.get(uid, None)
        g = g.sort_values("ds")
        y_tr = (g.loc[g["ds"] <= co, "y"] if co is not None else g["y"]).to_numpy(dtype=float)
        mae, mse = _scale_denoms(y_tr, season)
        rows.append({
            "unique_id": uid, "scale_mae": mae, "scale_mse": mse,
            "weight": float(np.abs(y_tr).sum()),
        })
    return pd.DataFrame(rows)


def rmsse(y_true: np.ndarray, y_pred: np.ndarray, scale_mse: float) -> float:
    """Root Mean Squared Scaled Error (M5 Accuracy). <1 -> better than in-sample naive."""
    if not np.isfinite(scale_mse) or scale_mse <= 0:
        return float("nan")
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2) / scale_mse))


def pinball(y_true: np.ndarray, q_pred: np.ndarray, alpha: float) -> float:
    """Pinball (quantile) loss for level alpha. Strictly proper, 0 = ideal."""
    y_true = np.asarray(y_true, dtype=float)
    q_pred = np.asarray(q_pred, dtype=float)
    d = y_true - q_pred
    return float(np.mean(np.maximum(alpha * d, (alpha - 1.0) * d)))


def _level_to_quantiles(level: int) -> tuple[float, float]:
    """Nixtla PI level -> (lo alpha, hi alpha). level=80 -> (0.10, 0.90)."""
    tail = (1.0 - level / 100.0) / 2.0
    return round(tail, 4), round(1.0 - tail, 4)


def evaluate_scaled(
    cv_df: pd.DataFrame,
    pred_col: str,
    panel: pd.DataFrame,
    season: int = 12,
    levels: list[int] | None = None,
    static: pd.DataFrame | None = None,
) -> dict:
    """Scaled metrics for intermittent + probabilistic forecasts.

      * RMSSE (point) - median and volume-weighted mean across series.
      * WSPL (Weighted Scaled Pinball Loss, M5 Uncertainty) - mean scaled pinball
        over the available quantiles from the PI levels (plus median=q0.5),
        weighted by series volume.
      * spl_by_quantile - breakdown per quantile; wspl_upper focuses on the upper
        quantiles (safety stock).
    """
    levels = levels or []
    sc = insample_scales(panel, cv_df, season).set_index("unique_id")

    # --- RMSSE per series ---
    g_mse = cv_df.groupby("unique_id")[["y", pred_col]].apply(
        lambda g: float(np.mean((g["y"].to_numpy(float) - g[pred_col].to_numpy(float)) ** 2))
    )
    scale_mse = sc["scale_mse"].reindex(g_mse.index)
    rmsse_ser = np.sqrt(g_mse / scale_mse).replace([np.inf, -np.inf], np.nan)
    w = sc["weight"].reindex(rmsse_ser.index).fillna(0.0)
    valid = rmsse_ser.notna()
    median_rmsse = float(rmsse_ser[valid].median()) if valid.any() else float("nan")
    wsum = float(w[valid].sum())
    wmean_rmsse = float((rmsse_ser[valid] * w[valid]).sum() / wsum) if wsum > 0 else float("nan")

    # --- available quantiles: alpha -> column ---
    qmap: dict[float, str] = {0.5: pred_col}
    for lvl in levels:
        lo_a, hi_a = _level_to_quantiles(lvl)
        lo_c, hi_c = f"{pred_col}-lo-{lvl}", f"{pred_col}-hi-{lvl}"
        if lo_c in cv_df.columns:
            qmap[lo_a] = lo_c
        if hi_c in cv_df.columns:
            qmap[hi_a] = hi_c

    # --- scaled pinball per (series, quantile), volume-weighted ---
    spl_by_q: dict[float, float] = {}
    for alpha, col in qmap.items():
        per_series = cv_df.groupby("unique_id")[["y", col]].apply(
            lambda g: pinball(g["y"].to_numpy(float), g[col].to_numpy(float), alpha)
        )
        scaled = (per_series / sc["scale_mae"].reindex(per_series.index)).replace([np.inf, -np.inf], np.nan)
        ww = sc["weight"].reindex(scaled.index).fillna(0.0)
        v = scaled.notna()
        denom = float(ww[v].sum())
        spl_by_q[alpha] = float((scaled[v] * ww[v]).sum() / denom) if denom > 0 else float("nan")

    wspl = float(np.nanmean(list(spl_by_q.values()))) if spl_by_q else float("nan")
    out = {
        "median_rmsse": median_rmsse,
        "wmean_rmsse": wmean_rmsse,
        "wspl": wspl,
        "spl_by_quantile": {f"q{round(a * 100, 1):g}": round(v, 4) for a, v in sorted(spl_by_q.items())},
    }
    upper = [v for a, v in spl_by_q.items() if a >= 0.85]
    if upper:
        out["wspl_upper"] = float(np.nanmean(upper))
    return out


def wspl_quantiles(
    cv_df: pd.DataFrame,
    qmap: dict[float, str],
    panel: pd.DataFrame,
    season: int = 12,
) -> dict:
    """WSPL over an explicit set of quantile columns {alpha: column_name}.

    For A/B direct quantile models (LGBM objective=quantile) vs conformal PI:
    the same weighted scaled pinball as evaluate_scaled, but with explicit columns.
    """
    sc = insample_scales(panel, cv_df, season).set_index("unique_id")
    spl_by_q: dict[float, float] = {}
    for alpha, col in qmap.items():
        if col not in cv_df.columns:
            continue
        per_series = cv_df.groupby("unique_id")[["y", col]].apply(
            lambda g: pinball(g["y"].to_numpy(float), g[col].to_numpy(float), alpha)
        )
        scaled = (per_series / sc["scale_mae"].reindex(per_series.index)).replace([np.inf, -np.inf], np.nan)
        ww = sc["weight"].reindex(scaled.index).fillna(0.0)
        v = scaled.notna()
        denom = float(ww[v].sum())
        spl_by_q[alpha] = float((scaled[v] * ww[v]).sum() / denom) if denom > 0 else float("nan")

    wspl = float(np.nanmean(list(spl_by_q.values()))) if spl_by_q else float("nan")
    upper = [v for a, v in spl_by_q.items() if a >= 0.85]
    return {
        "wspl": wspl,
        "wspl_upper": float(np.nanmean(upper)) if upper else float("nan"),
        "spl_by_quantile": {f"q{round(a * 100, 1):g}": round(v, 4) for a, v in sorted(spl_by_q.items())},
    }
