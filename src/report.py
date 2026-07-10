"""HTML evaluation report generation.

Contents:
  * Summary metrics table (ensemble + every individual model)
  * Per-series WAPE distribution (histogram) split by Syntetos-Boylan class
  * Per-channel aggregate bias bar chart
  * Total volume: actual vs forecast time series
  * PI coverage per level
  * Top-20 worst SKUs by WAPE (for procurement attention)
"""
from __future__ import annotations

from pathlib import Path
import base64
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _fig_to_b64(fig) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _plot_wape_distribution(per_series: pd.DataFrame, classes: pd.DataFrame) -> str:
    df = per_series.merge(classes[["unique_id", "class"]], on="unique_id")
    fig, ax = plt.subplots(figsize=(9, 4))
    df["wape_clip"] = df["wape"].clip(upper=3)
    for cls, grp in df.groupby("class"):
        ax.hist(grp["wape_clip"], bins=30, alpha=0.55, label=f"{cls} (n={len(grp)})")
    ax.axvline(df["wape"].median(), color="red", linestyle="--", label=f"median={df['wape'].median():.2f}")
    ax.set_xlabel("WAPE (clipped at 3)"); ax.set_ylabel("Series count")
    ax.set_title("Per-series WAPE by demand class"); ax.legend()
    return _fig_to_b64(fig)


def _plot_channel_bias(cv_df: pd.DataFrame, pred_col: str, static: pd.DataFrame) -> str:
    tmp = cv_df.merge(static[["unique_id", "channel"]], on="unique_id")
    agg = tmp.groupby(["channel", "cutoff"]).agg(y=("y", "sum"), pred=(pred_col, "sum")).reset_index()
    agg["bias_pct"] = 100 * (agg["pred"] - agg["y"]) / agg["y"].replace(0, np.nan)
    fig, ax = plt.subplots(figsize=(9, 4))
    order = agg.groupby("channel")["bias_pct"].median().sort_values().index
    data = [agg[agg["channel"] == c]["bias_pct"].dropna().values for c in order]
    ax.boxplot(data, tick_labels=order, vert=True)
    ax.axhline(0, color="grey", linestyle="--")
    ax.axhline(10, color="green", linestyle=":"); ax.axhline(-10, color="green", linestyle=":")
    ax.set_ylabel("bias (%)"); ax.set_title("Per-channel aggregate bias by CV window")
    return _fig_to_b64(fig)


def _plot_total_timeseries(panel: pd.DataFrame, forecast_df: pd.DataFrame, pred_col: str = "pred") -> str:
    hist = panel.groupby("ds")["y"].sum().reset_index()
    fc_total = forecast_df.groupby("ds")[pred_col].sum().reset_index()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(hist["ds"], hist["y"], label="actual", linewidth=1.5)
    ax.plot(fc_total["ds"], fc_total[pred_col], label="forecast", linewidth=1.8, color="red")
    # PI band if present
    for lvl in (95, 80):
        lo = f"pred_lo_{lvl}"; hi = f"pred_hi_{lvl}"
        if lo in forecast_df.columns and hi in forecast_df.columns:
            band = forecast_df.groupby("ds").agg(lo=(lo, "sum"), hi=(hi, "sum")).reset_index()
            ax.fill_between(band["ds"], band["lo"], band["hi"], alpha=0.15, label=f"PI{lvl}")
    ax.set_xlabel("month"); ax.set_ylabel("units"); ax.legend()
    ax.set_title("Total volume - historical vs forecast")
    return _fig_to_b64(fig)


def render_report(
    out_path: Path,
    cv_df: pd.DataFrame,
    per_series: pd.DataFrame,
    summary: dict,
    classes: pd.DataFrame,
    panel: pd.DataFrame,
    forecast_df: pd.DataFrame,
    static: pd.DataFrame,
    per_model_summary: pd.DataFrame | None = None,
    pi_info: dict | None = None,
):
    wape_png = _plot_wape_distribution(per_series, classes)
    chan_png = _plot_channel_bias(cv_df, "ensemble", static)
    total_png = _plot_total_timeseries(panel, forecast_df, "pred")

    worst = per_series.merge(classes[["unique_id", "class"]], on="unique_id") \
        .sort_values("wape", ascending=False).head(20)

    rows_metrics = "".join(
        f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in summary.items()
    )
    rows_worst = "".join(
        f"<tr><td>{r.unique_id}</td><td>{r['class']}</td>"
        f"<td>{r.wape:.2f}</td><td>{r.smape:.1f}</td><td>{r.bias_pct:.1f}</td></tr>"
        for _, r in worst.iterrows()
    )
    per_model_html = ""
    if per_model_summary is not None:
        per_model_html = "<h2>Reference: per-model metrics</h2>" + per_model_summary.to_html(
            float_format="%.3f", classes="tbl"
        )

    pi_html = ""
    if pi_info:
        pi_html = "<h2>PI coverage</h2><table class='tbl'>" + "".join(
            f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in pi_info.items()
        ) + "</table>"

    html = f"""<!doctype html>
<html lang='en'><head><meta charset='utf-8'>
<title>Forecast v2 - evaluation report</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#222}}
h1{{border-bottom:2px solid #333;padding-bottom:6px}}
h2{{margin-top:32px;color:#444}}
table.tbl{{border-collapse:collapse;margin:8px 0}}
table.tbl td,table.tbl th{{border:1px solid #ccc;padding:4px 10px;font-size:14px}}
img{{max-width:100%;border:1px solid #ddd;border-radius:4px}}
.kpi-ok{{color:#0a7;font-weight:600}}
.kpi-bad{{color:#c33;font-weight:600}}
</style></head><body>
<h1>Sales Forecast v2 - Evaluation Report</h1>
<p>Backtest CV: h=12, 2 windows. Per-class ensemble + TSB channel anchor (top-down rescale).</p>

<h2>Summary</h2><table class='tbl'>{rows_metrics}</table>
{pi_html}

<h2>Per-series WAPE distribution by class</h2>
<img src='data:image/png;base64,{wape_png}' alt='wape distribution'>

<h2>Per-channel aggregate bias (by CV window)</h2>
<img src='data:image/png;base64,{chan_png}' alt='channel bias'>

<h2>Total volume: actual vs forecast</h2>
<img src='data:image/png;base64,{total_png}' alt='total forecast'>

{per_model_html}

<h2>Worst 20 SKUs by WAPE (procurement attention)</h2>
<table class='tbl'>
<tr><th>unique_id</th><th>class</th><th>WAPE</th><th>sMAPE</th><th>bias%</th></tr>
{rows_worst}
</table>

</body></html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"  Report: {out_path}")
