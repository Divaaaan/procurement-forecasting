"""MLForecast wrapper: LightGBM with lag and calendar features.

One global model over all series (cross-learning) - typically wins over per-series
models for erratic/lumpy demand, where history is short and similar SKUs share signal.

Feature engineering:
  * lags = [1, 2, 3, 6, 12]
  * date features: month, quarter
  * static features: channel, region, price (from static_features.parquet)

PI: conformal prediction via `PredictionIntervals` built into MLForecast.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mlforecast import MLForecast
from mlforecast.utils import PredictionIntervals
from mlforecast.lag_transforms import RollingMean
import lightgbm as lgb

warnings.filterwarnings("ignore")


def _month_sin(dates):
    return np.sin(2 * np.pi * dates.month / 12)


def _month_cos(dates):
    return np.cos(2 * np.pi * dates.month / 12)


# Month-regime dummies complementing the smooth Fourier terms below. Smooth
# harmonics understate sharp regime switches (a demand ramp that doubles
# month-over-month), so the pipeline also feeds explicit month indicators.
# The exact month sets are a tunable: pick the regime months of YOUR market's
# seasonal calendar when adapting the pipeline.

def _is_january(dates):
    # post-holiday dip / returns month
    return (dates.month == 1).astype("int8")


def _is_december(dates):
    # year-end peak (budget spending, pre-holiday retail)
    return (dates.month == 12).astype("int8")


def _is_summer(dates):
    # June-August: summer demand regime
    return dates.month.isin([6, 7, 8]).astype("int8")


def _is_may(dates):
    return (dates.month == 5).astype("int8")


def _is_feb_mar(dates):
    return dates.month.isin([2, 3]).astype("int8")


def _is_spring_ramp(dates):
    # April-May: spring demand ramp. Kept as an explicit dummy because smooth
    # Fourier terms understate regime switches like this.
    return dates.month.isin([4, 5]).astype("int8")


def _is_sept_peak(dates):
    # September: autumn demand peak
    return (dates.month == 9).astype("int8")


def _month_sin2(dates):
    # 2nd Fourier harmonic - sharper seasonal profile than the smooth 1st (sin/cos)
    return np.sin(4 * np.pi * dates.month / 12)


def _month_cos2(dates):
    return np.cos(4 * np.pi * dates.month / 12)


def _default_lgb(n_jobs: int = 6, **overrides):
    # objective='tweedie' (power=1.2) is robust to the zero-inflation and right-skew
    # typical of intermittent/lumpy sales; the default MSE understates rare spikes.
    params = dict(
        objective="tweedie",
        tweedie_variance_power=1.2,
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.5,
        n_jobs=n_jobs,
        verbosity=-1,
        random_state=42,
    )
    params.update(overrides)
    return lgb.LGBMRegressor(**params)


def _quantile_lgb(alpha: float, n_jobs: int = 6, **overrides):
    """LightGBM with pinball loss (objective='quantile') - direct forecast of quantile alpha.

    Minimizes exactly the pinball/WSPL component, so q80/q95 for procurement are more
    accurate than conformal width inflation (calibrate_pi yields x5-12 of the median on
    lumpy demand). Same reg/tree params as the point model, for comparability.
    """
    params = dict(
        objective="quantile",
        alpha=alpha,
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.5,
        n_jobs=n_jobs,
        verbosity=-1,
        random_state=42,
    )
    params.update(overrides)
    return lgb.LGBMRegressor(**params)


def quantile_cols(quantiles: list[float]) -> list[str]:
    """Quantile column names in ascending alpha order (LGBM_q50, LGBM_q80, ...)."""
    return [f"LGBM_q{int(round(q * 100))}" for q in sorted(quantiles)]


def _enforce_monotone(df: pd.DataFrame, quantiles: list[float]) -> pd.DataFrame:
    """Post-hoc guard against quantile crossing: row-wise non-decreasing quantiles.

    Separate GB models per alpha can cross (q80 > q95) - an invalid distribution.
    A cheap sort (cummax in ascending alpha order) fixes it.
    """
    cols = [c for c in quantile_cols(quantiles) if c in df.columns]
    if len(cols) >= 2:
        df[cols] = np.maximum.accumulate(df[cols].to_numpy(dtype=float), axis=1)
    return df


@dataclass
class MLRunner:
    freq: str = "MS"
    n_jobs: int = 6  # threads for LightGBM and MLForecast; pipeline overrides from config
    lags: list[int] = field(default_factory=lambda: [1, 2, 3, 6, 12, 24])
    date_features: list = field(default_factory=lambda: [
        "month", "quarter", "year",
        _month_sin, _month_cos,
        _is_january, _is_december, _is_summer,
        _is_may, _is_feb_mar,
        _is_spring_ramp, _is_sept_peak, _month_sin2, _month_cos2,
    ])
    # Quantiles for quantile-LGBM (pinball). q50=median, q80=safety_quantile, q95=upper.
    # NOTE: LGBM_q* are NOT point models; the pipeline excludes them from the point ensemble.
    quantiles: list[float] = field(default_factory=lambda: [0.5, 0.8, 0.95])

    def _mlf(self) -> MLForecast:
        models = {"LGBM": _default_lgb(n_jobs=self.n_jobs)}
        for q in self.quantiles:
            models[f"LGBM_q{int(round(q * 100))}"] = _quantile_lgb(q, n_jobs=self.n_jobs)
        return MLForecast(
            models=models,
            freq=self.freq,
            lags=self.lags,
            # rolling means on lag 1 = smoothed trends over the last 3/6/12 months,
            # helping smooth/seasonal series lock onto direction.
            lag_transforms={
                1: [RollingMean(window_size=3), RollingMean(window_size=6), RollingMean(window_size=12)],
            },
            date_features=self.date_features,
            num_threads=self.n_jobs,
        )

    def _prepare(self, Y_df: pd.DataFrame, static: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        # item_name is near-unique text per SKU, useless for cross-learning LGBM
        # (hundreds of levels, zero generalization). Same for item_id (already excluded).
        drop_cols = {"unique_id", "item_id", "item_name"}
        static_cols = [c for c in static.columns if c not in drop_cols]
        df = Y_df.merge(static[["unique_id"] + static_cols], on="unique_id", how="left")
        # LightGBM does not accept object dtype - cast all non-numeric columns to category
        for c in static_cols:
            if df[c].dtype == "object":
                df[c] = df[c].astype("category")
        return df, static_cols

    def cross_validate(
        self,
        Y_df: pd.DataFrame,
        static: pd.DataFrame,
        h: int,
        step_size: int = 3,
        n_windows: int = 2,
        levels: list[int] | None = None,
    ) -> pd.DataFrame:
        # ML conformal intervals need 25+ months per series; with min_history_months=18
        # and CV trimming more, there is not enough. Use LGBM as a point forecaster in
        # the ensemble; PIs come from the stats stack.
        df, static_cols = self._prepare(Y_df, static)
        mlf = self._mlf()
        cv = mlf.cross_validation(
            df=df, h=h, step_size=step_size, n_windows=n_windows,
            static_features=static_cols,
        )
        if "unique_id" not in cv.columns:
            cv = cv.reset_index()
        cv = _enforce_monotone(cv, self.quantiles)
        return cv

    def forecast(
        self,
        Y_df: pd.DataFrame,
        static: pd.DataFrame,
        h: int,
        levels: list[int] | None = None,
    ) -> pd.DataFrame:
        df, static_cols = self._prepare(Y_df, static)
        mlf = self._mlf()
        mlf.fit(df=df, static_features=static_cols)
        fc = mlf.predict(h=h)
        if "unique_id" not in fc.columns:
            fc = fc.reset_index()
        fc = _enforce_monotone(fc, self.quantiles)
        return fc
