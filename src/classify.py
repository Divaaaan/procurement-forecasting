"""Syntetos-Boylan demand-pattern classification.

ADI   = average interval between non-zero observations (in months).
CV^2  = (std / mean)^2 of non-zero demand.

           CV^2 <= 0.49      CV^2 > 0.49
ADI <= 1.32    Smooth           Erratic
ADI >  1.32    Intermittent     Lumpy
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import load_config, processed_path


def compute_metrics(y: np.ndarray) -> tuple[float, float]:
    n = len(y)
    nonzero = y[y > 0]
    k = len(nonzero)
    if k == 0:
        return float("inf"), float("inf")
    adi = n / k
    mean = nonzero.mean()
    cv2 = float("inf") if mean == 0 else (nonzero.std(ddof=0) / mean) ** 2
    return float(adi), float(cv2)


def classify_series(adi: float, cv2: float, adi_thr: float = 1.32, cv2_thr: float = 0.49) -> str:
    if adi <= adi_thr and cv2 <= cv2_thr:
        return "smooth"
    if adi > adi_thr and cv2 <= cv2_thr:
        return "intermittent"
    if adi <= adi_thr and cv2 > cv2_thr:
        return "erratic"
    return "lumpy"


def classify_panel(panel: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    adi_thr = cfg["classify"]["adi_threshold"]
    cv2_thr = cfg["classify"]["cv2_threshold"]

    rows = []
    for uid, grp in panel.groupby("unique_id", sort=False):
        y = grp.sort_values("ds")["y"].to_numpy(dtype=float)
        adi, cv2 = compute_metrics(y)
        rows.append({
            "unique_id": uid,
            "n_months": len(y),
            "n_nonzero": int((y > 0).sum()),
            "mean_nonzero": float(y[y > 0].mean()) if (y > 0).any() else 0.0,
            "adi": adi,
            "cv2": cv2,
            "class": classify_series(adi, cv2, adi_thr, cv2_thr),
        })
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    panel = pd.read_parquet(processed_path("monthly_panel.parquet", cfg))
    classes = classify_panel(panel, cfg)
    classes.to_parquet(processed_path("series_classes.parquet", cfg), index=False)

    summary = classes["class"].value_counts().sort_index()
    print("Class distribution:")
    print(summary.to_string())
    print(f"\nTotal series: {len(classes)}")
    print(f"Mean ADI: {classes['adi'].replace(np.inf, np.nan).mean():.2f}")
    print(f"Mean CV^2: {classes['cv2'].replace(np.inf, np.nan).mean():.2f}")


if __name__ == "__main__":
    main()
