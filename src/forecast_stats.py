"""StatsForecast wrapper: cross-validation + final forecast with PI.

Model set:
  * AutoETS / AutoARIMA - best on smooth
  * CrostonSBA / CrostonOptimized / IMAPA / TSB - best on intermittent/lumpy/erratic
  * HistoricAverage - fallback / reference
  * SeasonalNaive - simple baseline for comparison

PIs are built via conformal prediction (built into StatsForecast for models without
analytic PIs) - enabled via `prediction_intervals=ConformalIntervals(...)`.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from statsforecast import StatsForecast
from statsforecast.models import (
    AutoETS,
    AutoARIMA,
    AutoCES,
    CrostonClassic,
    CrostonOptimized,
    CrostonSBA,
    IMAPA,
    TSB,
    SeasonalNaive,
    HistoricAverage,
)
from statsforecast.utils import ConformalIntervals

warnings.filterwarnings("ignore")


def build_models(season_length: int = 12, conformal: ConformalIntervals | None = None) -> list:
    pi_kw = {"prediction_intervals": conformal} if conformal is not None else {}
    return [
        AutoETS(season_length=season_length, **pi_kw),
        AutoARIMA(season_length=season_length, **pi_kw),
        AutoCES(season_length=season_length, **pi_kw),
        CrostonClassic(**pi_kw),
        CrostonOptimized(**pi_kw),
        CrostonSBA(**pi_kw),
        IMAPA(**pi_kw),
        TSB(alpha_d=0.2, alpha_p=0.2, **pi_kw),
        SeasonalNaive(season_length=season_length, **pi_kw),
        HistoricAverage(**pi_kw),
    ]


@dataclass
class StatsRunner:
    season_length: int = 12
    freq: str = "MS"
    n_jobs: int = 6  # parallelism cap; pipeline overrides from config compute.n_jobs

    def _sf(self, conformal_h: int | None = None) -> StatsForecast:
        kwargs = dict(freq=self.freq, n_jobs=self.n_jobs, fallback_model=HistoricAverage(), verbose=False)
        conformal = ConformalIntervals(h=conformal_h, n_windows=2) if conformal_h is not None else None
        models = build_models(self.season_length, conformal=conformal)
        return StatsForecast(models=models, **kwargs)

    def cross_validate(
        self,
        Y_df: pd.DataFrame,
        h: int,
        step_size: int = 3,
        n_windows: int = 2,
        levels: list[int] | None = None,
    ) -> pd.DataFrame:
        sf = self._sf(conformal_h=h if levels else None)
        cv = sf.cross_validation(df=Y_df, h=h, step_size=step_size, n_windows=n_windows, level=levels or [])
        if "unique_id" not in cv.columns:
            cv = cv.reset_index()
        return cv

    def forecast(
        self,
        Y_df: pd.DataFrame,
        h: int,
        levels: list[int] | None = None,
    ) -> pd.DataFrame:
        sf = self._sf(conformal_h=h if levels else None)
        sf.fit(df=Y_df)
        fc = sf.predict(h=h, level=levels or [])
        if "unique_id" not in fc.columns:
            fc = fc.reset_index()
        return fc


def model_cols(df: pd.DataFrame) -> list[str]:
    """Names of forecast columns (excluding system columns and PIs)."""
    sys_cols = {"unique_id", "ds", "cutoff", "y"}
    return [
        c for c in df.columns
        if c not in sys_cols and not any(s in c for s in ("-lo-", "-hi-"))
    ]
