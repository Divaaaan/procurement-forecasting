"""NeuralForecast (GPU) wrapper: NHITS + PatchTST, trained on CUDA.

Used as a complement to StatsForecast in the ensemble. On intermittent/lumpy
series no significant gain is expected (that is the data limit), but on
smooth/erratic series with enough history neural models can add +10-20% accuracy.

Parameters:
  * input_size = 24 months (2 seasons) - a standard choice
  * max_steps = 300 for both models (with early stopping)
  * batch_size = 32 (fits in 16GB VRAM)
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


@dataclass
class NeuralRunner:
    freq: str = "MS"
    input_size: int = 24
    max_steps: int = 300
    batch_size: int = 32
    auto_trials: int = 0  # >0 enables auto-tuning

    def _build(self, h: int, accelerator: str = "gpu"):
        from neuralforecast import NeuralForecast
        from neuralforecast.models import NHITS, PatchTST

        if self.auto_trials > 0:
            return self._build_auto(h=h, accelerator=accelerator)

        common_kw = dict(
            h=h,
            input_size=self.input_size,
            max_steps=self.max_steps,
            batch_size=self.batch_size,
            accelerator=accelerator,
            enable_progress_bar=False,
            random_seed=42,
            scaler_type="standard",
            start_padding_enabled=True,  # for short series
        )
        models = [
            NHITS(**common_kw, alias="NHITS"),
            PatchTST(**common_kw, alias="PatchTST"),
        ]
        return NeuralForecast(models=models, freq=self.freq)

    def _build_auto(self, h: int, accelerator: str = "gpu"):
        """Auto-tuning variants via optuna. Custom config with short input_size,
        because per-series history is limited and CV trims 15+ months."""
        from neuralforecast import NeuralForecast
        from neuralforecast.auto import AutoNHITS, AutoPatchTST, AutoDLinear

        def _nhits_config(trial):
            return {
                "input_size": trial.suggest_categorical("input_size", [h, 2 * h]),
                "n_pool_kernel_size": trial.suggest_categorical("n_pool_kernel_size", [[2, 2, 1], [4, 2, 1]]),
                "n_freq_downsample": trial.suggest_categorical("n_freq_downsample", [[168, 24, 1], [24, 12, 1], [4, 2, 1]]),
                "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
                "max_steps": 500,
                "batch_size": 32,
                "start_padding_enabled": True,
                "scaler_type": "standard",
                "random_seed": 42,
            }

        def _patchtst_config(trial):
            return {
                "input_size": trial.suggest_categorical("input_size", [h, 2 * h]),
                "hidden_size": trial.suggest_categorical("hidden_size", [64, 128]),
                "n_heads": trial.suggest_categorical("n_heads", [4, 8]),
                "patch_len": trial.suggest_categorical("patch_len", [4, 6]),
                "stride": 2,
                "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
                "max_steps": 500,
                "batch_size": 32,
                "start_padding_enabled": True,
                "scaler_type": "standard",
                "random_seed": 42,
            }

        def _dlinear_config(trial):
            return {
                "input_size": trial.suggest_categorical("input_size", [h, 2 * h]),
                "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
                "max_steps": 500,
                "batch_size": 32,
                "start_padding_enabled": True,
                "scaler_type": "standard",
                "random_seed": 42,
            }

        auto_kw = dict(
            h=h,
            backend="optuna",
            num_samples=self.auto_trials,
            gpus=1 if accelerator == "gpu" else 0,
        )
        models = [
            AutoNHITS(**auto_kw, config=_nhits_config, alias="NHITS"),
            AutoPatchTST(**auto_kw, config=_patchtst_config, alias="PatchTST"),
            AutoDLinear(**auto_kw, config=_dlinear_config, alias="DLinear"),
        ]
        return NeuralForecast(models=models, freq=self.freq)

    def cross_validate(
        self,
        Y_df: pd.DataFrame,
        h: int,
        step_size: int = 3,
        n_windows: int = 2,
        accelerator: str = "gpu",
    ) -> pd.DataFrame:
        nf = self._build(h=h, accelerator=accelerator)
        cv = nf.cross_validation(df=Y_df, step_size=step_size, n_windows=n_windows)
        if "unique_id" not in cv.columns:
            cv = cv.reset_index()
        return cv

    def forecast(
        self,
        Y_df: pd.DataFrame,
        h: int,
        accelerator: str = "gpu",
    ) -> pd.DataFrame:
        nf = self._build(h=h, accelerator=accelerator)
        nf.fit(df=Y_df)
        fc = nf.predict()
        if "unique_id" not in fc.columns:
            fc = fc.reset_index()
        return fc
