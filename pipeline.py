"""End-to-end forecasting pipeline.

Stages:
  1. data.load_cleaned
  2. aggregate.aggregate_to_monthly + filters + static features + client shares
  3. classify (Syntetos-Boylan)
  4. forecast_stats: CV + final forecast with PI (10 models)
  5. forecast_ml: CV + final forecast with PI (LightGBM cross-learning)
  6. ensemble: weighted combination by per-series WAPE
  7. reconcile: top-down rescale (Total -> channel -> item_id)
  8. disaggregate: split across clients (optional)
  9. evaluate: metrics + report
  10. write outputs

Run:
    python pipeline.py --horizon 14
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import load_config, processed_path, PROJECT_ROOT
from src.data import load_cleaned
from src.aggregate import aggregate_to_monthly, apply_filters, build_static_features, build_client_shares
from src.classify import classify_panel
from src.forecast_stats import StatsRunner, model_cols as stats_model_cols
from src.forecast_ml import MLRunner
from src.ensemble import compute_weights, apply_weights
from src.reconcile import forecast_channels, top_down_rescale, identify_lumpy_giants
from src.evaluate import evaluate_point, evaluate_pi, evaluate_scaled, wspl_quantiles
from src.disaggregate import disaggregate_to_clients
from src.calibrate_pi import compute_scale_factors, apply_scale
from src.report import render_report
from src.tiers import compute_tiers, tier_summary, TierConfig
from src.tier_b_aggregate import tier_b_forecast
from src.tier_c_rule import tier_c_forecast
from src.cold_start import cold_start_forecast
from src.recommend import build_recommendation, write_recommendation_xlsx


def step(msg: str):
    print(f"\n{'=' * 60}\n[{time.strftime('%H:%M:%S')}] {msg}\n{'=' * 60}")


def run(horizon: int, skip_ml: bool = False, skip_reconcile: bool = False, use_neural: bool = False,
        asof: str | None = None) -> None:
    cfg = load_config()
    levels = cfg["forecast"]["levels"]
    backtest_h = cfg["forecast"]["backtest_horizon"]
    step_size = cfg["forecast"]["cv_step_size"]
    season = cfg["forecast"]["season_length"]
    n_jobs = cfg.get("compute", {}).get("n_jobs", 6)
    n_windows = 2

    # 1-2. Data + aggregate
    step("1-2. Loading + aggregating data")
    df = load_cleaned(cfg)
    panel = aggregate_to_monthly(df, cfg)
    if asof is not None:
        # Honest backtest: clip BOTH df and panel to the as-of date BEFORE filters
        # and static features, so price/region/client-shares (built from df) and
        # the active-series filter (built from panel) never peek past `asof`.
        asof_ts = pd.Timestamp(asof)
        df = df[df["date"] <= asof_ts]
        panel = panel[panel["ds"] <= asof_ts].reset_index(drop=True)
        print(f"  [asof={asof}] df+panel clipped to {panel['ds'].max().date()}, "
              f"{panel['unique_id'].nunique()} series")
    panel = apply_filters(panel, cfg)
    static = build_static_features(df, panel)
    shares = build_client_shares(df, panel)
    print(f"  {panel['unique_id'].nunique()} series, {len(panel):,} observations")

    panel.to_parquet(processed_path("monthly_panel.parquet", cfg), index=False)
    static.to_parquet(processed_path("static_features.parquet", cfg), index=False)
    shares.to_parquet(processed_path("client_shares.parquet", cfg), index=False)

    # 2b. Compute tiers now - needed to exclude NEW SKUs from stats/ML CV
    # (their history is too short for cross_validation horizon=6 x n_windows=2).
    # NEW SKUs are forecast separately in step 9b via cold_start_forecast.
    tier_cfg = cfg.get("tiers", {})
    filters_cfg = cfg.get("filters", {})
    tiers = compute_tiers(panel, static, TierConfig(
        a_cutoff=tier_cfg.get("a_cutoff", 0.80),
        b_cutoff=tier_cfg.get("b_cutoff", 0.95),
        lookback_months=tier_cfg.get("lookback_months", 12),
        min_history_months=filters_cfg.get("min_history_months", 18),
        new_sku_recent_months=filters_cfg.get("new_sku_recent_months", 3),
    ))
    new_ids = set(tiers.loc[tiers["tier"] == "NEW", "unique_id"])
    est_panel = panel[~panel["unique_id"].isin(new_ids)].reset_index(drop=True)
    print(f"  Tier NEW: {len(new_ids)} SKUs excluded from stats/ML (cold-start in step 9b)")
    print(f"  Established panel for stats/ML: {est_panel['unique_id'].nunique()} series")

    # 3. Classify (established only)
    step("3. Classifying demand patterns")
    classes = classify_panel(est_panel, cfg)
    classes.to_parquet(processed_path("series_classes.parquet", cfg), index=False)
    print(classes["class"].value_counts().to_string())

    Y_df = est_panel[["unique_id", "ds", "y"]].copy()

    # 4. Stats forecast
    step(f"4. StatsForecast CV (h={backtest_h}, n_windows={n_windows})")
    stats = StatsRunner(season_length=season, n_jobs=n_jobs)
    t0 = time.time()
    cv_stats = stats.cross_validate(Y_df, h=backtest_h, step_size=step_size, n_windows=n_windows, levels=levels)
    print(f"  CV done in {time.time() - t0:.1f}s, shape={cv_stats.shape}")

    step(f"4b. StatsForecast final fit + predict (h={horizon})")
    t0 = time.time()
    fc_stats = stats.forecast(Y_df, h=horizon, levels=levels)
    print(f"  Forecast done in {time.time() - t0:.1f}s, shape={fc_stats.shape}")

    # 5. ML forecast
    if not skip_ml:
        step(f"5. MLForecast CV (h={backtest_h})")
        ml = MLRunner(n_jobs=n_jobs)
        t0 = time.time()
        try:
            cv_ml = ml.cross_validate(Y_df, static, h=backtest_h, step_size=step_size, n_windows=n_windows, levels=levels)
            print(f"  ML CV done in {time.time() - t0:.1f}s, shape={cv_ml.shape}")
        except Exception as e:
            print(f"  [WARN] ML CV failed: {type(e).__name__}: {e}. Continuing without ML.")
            cv_ml = None

        if cv_ml is not None:
            step(f"5b. MLForecast fit + predict (h={horizon})")
            fc_ml = ml.forecast(Y_df, static, h=horizon, levels=levels)
            # Merge: cv_ml and fc_ml carry the 'LGBM' column + its PI
            cv_all = cv_stats.merge(
                cv_ml[[c for c in cv_ml.columns if c not in {"cutoff", "y"} or c in {"unique_id", "ds"}]],
                on=["unique_id", "ds"], how="inner",
            )
            # fc_all: extend the stats forecast with columns from fc_ml
            fc_all = fc_stats.merge(fc_ml, on=["unique_id", "ds"], how="left")
        else:
            cv_all, fc_all = cv_stats, fc_stats
    else:
        cv_all, fc_all = cv_stats, fc_stats

    # 5c. NeuralForecast (GPU) - optional
    if use_neural:
        auto_trials = cfg.get("neural", {}).get("auto_trials", 0)
        label = f"Auto (trials={auto_trials})" if auto_trials > 0 else "default"
        step(f"5c. NeuralForecast CV (GPU, {label}) h={backtest_h}")
        try:
            from src.forecast_neural import NeuralRunner
            nr = NeuralRunner(input_size=24, max_steps=300, auto_trials=auto_trials)
            t0 = time.time()
            cv_nr = nr.cross_validate(Y_df, h=backtest_h, step_size=step_size, n_windows=n_windows, accelerator="gpu")
            print(f"  Neural CV done in {time.time() - t0:.1f}s, shape={cv_nr.shape}")
            step(f"5d. NeuralForecast forecast h={horizon}")
            fc_nr = nr.forecast(Y_df, h=horizon, accelerator="gpu")
            cv_all = cv_all.merge(cv_nr.drop(columns=["y", "cutoff"], errors="ignore"),
                                  on=["unique_id", "ds"], how="inner")
            fc_all = fc_all.merge(fc_nr, on=["unique_id", "ds"], how="left")
        except Exception as e:
            print(f"  [WARN] Neural skipped: {type(e).__name__}: {e}")

    # 6. Ensemble
    step("6. Ensemble weights from CV + apply to forecast")
    mcols = [c for c in stats_model_cols(fc_all) if c in cv_all.columns]
    # quantile-LGBM columns (LGBM_q*) are not point models (they are quantiles for PI/
    # safety stock); exclude them from the point ensemble, else they skew the averaged forecast.
    mcols = [c for c in mcols if not c.startswith("LGBM_q")]
    print(f"  models used in ensemble: {mcols}")
    ensemble_mode = getattr(run, "_ensemble_mode_override", None) or cfg.get("ensemble", {}).get("mode", "class")
    weights = compute_weights(cv_all, mcols, mode=ensemble_mode, classes_df=classes, static_df=static, top_k=3)
    print(f"  mode={ensemble_mode}, weights rows: {len(weights)}")
    ensemble_fc = apply_weights(fc_all, weights, mcols, levels=levels)

    # Ensemble backtest - for evaluation
    ensemble_cv = apply_weights(
        cv_all.rename(columns={}),  # ensure cv_all has the same model cols
        weights,
        mcols,
        levels=levels,
    )
    # apply_weights drops 'y' and 'cutoff' - restore them
    ensemble_cv = ensemble_cv.merge(cv_all[["unique_id", "ds", "cutoff", "y"]], on=["unique_id", "ds"], how="left")

    # 6b. Calibrate PI on CV residuals per class/series
    step("6b. Calibrating prediction intervals")
    scales = compute_scale_factors(ensemble_cv, "ensemble", levels, classes)
    print(f"  calibration (asymmetric lo/hi) computed: {len(scales)} rows; "
          f"median k_hi by level: {scales.groupby('level')['k_hi'].median().round(2).to_dict()}")
    ensemble_fc = apply_scale(ensemble_fc, scales, "ensemble", levels)
    ensemble_cv = apply_scale(ensemble_cv, scales, "ensemble", levels)

    # 7. Reconcile (top-down rescale to the TSB channel-level forecast) - final output only.
    if not skip_reconcile:
        step("7. Top-down rescale of final forecast against channel-level TSB")
        reconcile_mode = cfg.get("reconcile", {}).get("mode", "winner")
        # lumpy giants (large SKUs with bursty demand) distort channel bias-correction -
        # exclude them from the anchor + rescale; they pass through their own ensemble forecast.
        lumpy_ids = identify_lumpy_giants(panel)
        print(f"  lumpy giants excluded from channel rescale: {len(lumpy_ids)} SKUs")
        chan_fc = forecast_channels(
            panel, static, h=horizon, season_length=season, levels=levels, mode=reconcile_mode,
            exclude_ids=lumpy_ids, n_jobs=n_jobs,
        )
        print(f"  channel_fc shape={chan_fc.shape}, channels={chan_fc['channel'].unique().tolist()}")
        ensemble_fc = top_down_rescale(ensemble_fc, static, chan_fc, pred_col="ensemble",
                                       levels=levels, exclude_ids=lumpy_ids)
        print("  final forecast rescaled (per-SKU shape x channel-level TSB anchor)")

    # 8. Evaluate
    step("8. Evaluation (backtest metrics)")
    eval_ensemble = evaluate_point(ensemble_cv, "ensemble", static=static)
    print(f"  Ensemble median WAPE:        {eval_ensemble['median_wape']:.3f}")
    print(f"  Ensemble median sMAPE:       {eval_ensemble['median_smape']:.1f}%")
    print(f"  Ensemble aggregate |bias|:   {eval_ensemble['aggregate_bias_median_abs']:.2f}%")
    if "per_channel_bias" in eval_ensemble:
        print(f"  Per-channel |bias| (median): {eval_ensemble['per_channel_bias']}")

    pi_results = evaluate_pi(ensemble_cv, "ensemble", levels)
    print(f"  PI coverage: {pi_results}")

    # Scaled metrics (M5): RMSSE for the point + WSPL for quantiles - correct on
    # intermittent demand (WAPE/sMAPE are median-biased and divide by ~0). est_panel = train history.
    scaled = evaluate_scaled(ensemble_cv, "ensemble", est_panel, season=season, levels=levels, static=static)
    print(f"  Ensemble median RMSSE:       {scaled['median_rmsse']:.3f}  (vol-wt {scaled['wmean_rmsse']:.3f}; <1 = better than naive)")
    print(f"  Ensemble WSPL:               {scaled['wspl']:.3f}"
          + (f"  (upper q: {scaled['wspl_upper']:.3f})" if "wspl_upper" in scaled else ""))
    print(f"  Scaled pinball by quantile:  {scaled['spl_by_quantile']}")

    # A/B: direct quantile-LGBM (objective=quantile, pinball) vs ensemble conformal PI.
    # Goal of step 2 - more accurate q80/q95 for safety stock without inflating width (calibrate_pi).
    qcols = {a: f"LGBM_q{int(round(a * 100))}" for a in (0.5, 0.8, 0.95)}
    qcols = {a: c for a, c in qcols.items() if c in cv_all.columns}
    if qcols:
        qb = wspl_quantiles(cv_all, qcols, est_panel, season=season)
        print(f"  [A/B] quantile-LGBM WSPL:    {qb['wspl']:.3f}  (upper q: {qb['wspl_upper']:.3f})  by-q={qb['spl_by_quantile']}")
        print(f"        ensemble conformal:    {scaled['wspl']:.3f}  (upper q: {scaled.get('wspl_upper', float('nan')):.3f})")

    # Honest held-out: weights + calibration are fit on the OLDER CV windows, and
    # evaluated on the most recent window that selection/calibration never touched.
    # The main metrics above are in-sample (selection+eval on the same CV) -> optimistic.
    try:
        _cuts = sorted(cv_all["cutoff"].dropna().unique())
        if len(_cuts) >= 2:
            _ho = _cuts[-1]
            _tr = cv_all[cv_all["cutoff"] != _ho]
            _te = cv_all[cv_all["cutoff"] == _ho]
            _w = compute_weights(_tr, mcols, mode=ensemble_mode, classes_df=classes, static_df=static, top_k=3)
            _tr_ens = apply_weights(_tr, _w, mcols, levels=levels).merge(
                _tr[["unique_id", "ds", "cutoff", "y"]], on=["unique_id", "ds"], how="left")
            _sc = compute_scale_factors(_tr_ens, "ensemble", levels, classes)
            _te_ens = apply_weights(_te, _w, mcols, levels=levels).merge(
                _te[["unique_id", "ds", "cutoff", "y"]], on=["unique_id", "ds"], how="left")
            _te_ens = apply_scale(_te_ens, _sc, "ensemble", levels)
            _hs = evaluate_scaled(_te_ens, "ensemble", est_panel, season=season, levels=levels)
            _hp = evaluate_pi(_te_ens, "ensemble", levels)
            print(f"  [HONEST held-out cutoff={pd.Timestamp(_ho).date()}] "
                  f"RMSSE={_hs['median_rmsse']:.3f}  WSPL={_hs['wspl']:.3f}  cov={_hp}")
            print(f"    (in-sample: RMSSE={scaled['median_rmsse']:.3f} WSPL={scaled['wspl']:.3f} "
                  f"- difference = optimism of selection+calibration)")
    except Exception as e:
        print(f"  [WARN] honest holdout skipped: {type(e).__name__}: {e}")

    # Best single model for reference
    print("\n  -- Reference: best single model by aggregate bias --")
    for m in mcols:
        try:
            r = evaluate_point(cv_all, m)
            print(f"    {m:20s}  WAPE={r['median_wape']:.3f}  |agg_bias|={r['aggregate_bias_median_abs']:.2f}%")
        except Exception:
            pass

    # 9. Save outputs
    step("9. Writing outputs")
    out_fc = Path(cfg["outputs"]["forecasts_dir"])
    out_rep = Path(cfg["outputs"]["reports_dir"])
    out_fc.mkdir(parents=True, exist_ok=True)
    out_rep.mkdir(parents=True, exist_ok=True)

    # final forecast + metadata
    final = ensemble_fc.merge(static[["unique_id", "item_id", "channel"]], on="unique_id", how="left")
    final = final.rename(columns={"ensemble": "pred"})
    for lvl in levels:
        lo, hi = f"ensemble-lo-{lvl}", f"ensemble-hi-{lvl}"
        if lo in final.columns:
            final = final.rename(columns={lo: f"pred_lo_{lvl}", hi: f"pred_hi_{lvl}"})
    final = final[["item_id", "channel", "unique_id", "ds", "pred"] +
                  [c for c in final.columns if c.startswith("pred_lo_") or c.startswith("pred_hi_")]]
    final.to_parquet(out_fc / "forecast_monthly.parquet", index=False)
    final.to_csv(out_fc / "forecast_monthly.csv", index=False, encoding="utf-8-sig")
    print(f"  {out_fc / 'forecast_monthly.parquet'}: {len(final)} rows")

    # per-client
    pred_cols = ["pred"] + [c for c in final.columns if c.startswith("pred_lo_") or c.startswith("pred_hi_")]
    clients = disaggregate_to_clients(final, shares, pred_cols)
    clients = clients.merge(static[["unique_id", "item_id", "channel"]], on="unique_id", how="left")
    clients.to_parquet(out_fc / "forecast_monthly_with_client.parquet", index=False)
    clients.to_csv(out_fc / "forecast_monthly_with_client.csv", index=False, encoding="utf-8-sig")
    print(f"  {out_fc / 'forecast_monthly_with_client.parquet'}: {len(clients)} rows (+ CSV)")

    # 9b. Tier-aware override + order recommendation
    # tiers were already computed in step 2b (to exclude NEW from stats/ML CV).
    step("9b. Tier-aware override (Tier B aggregate, Tier C rule-based, Tier NEW cold-start)")
    print("  Tier distribution:")
    print(tier_summary(tiers).to_string())

    has_brand = "brand" in static.columns
    if has_brand:
        b_fc = tier_b_forecast(panel, static, tiers, horizon=horizon, season_length=season, levels=levels,
                               n_jobs=n_jobs)
    else:
        print("  [WARN] no brand in static - Tier B skipped, per-SKU ensemble kept")
        b_fc = pd.DataFrame()
    c_fc = tier_c_forecast(panel, tiers,
                            horizon=horizon,
                            safety_quantile=cfg.get("procurement", {}).get("safety_quantile", 0.80),
                            lookback_months=tier_cfg.get("lookback_months", 12))
    new_fc = cold_start_forecast(
        panel, static, tiers,
        horizon=horizon,
        lookback_months=tier_cfg.get("lookback_months", 12),
        recent_sku_window=filters_cfg.get("new_sku_recent_months", 3),
    )

    final_tiered = final.merge(tiers[["unique_id", "tier"]], on="unique_id", how="left")
    a_mask = final_tiered["tier"] == "A"
    pieces = [final_tiered[a_mask]]

    pred_pi_cols = [c for c in final_tiered.columns
                    if c == "pred" or c.startswith("pred_lo_") or c.startswith("pred_hi_")]

    def _attach_meta(fc_df, tier_label):
        if fc_df.empty:
            return pd.DataFrame(columns=final_tiered.columns)
        out = fc_df.merge(static[["unique_id", "item_id", "channel"]], on="unique_id", how="left")
        for c in pred_pi_cols:
            if c not in out.columns:
                out[c] = 0.0
        out["tier"] = tier_label
        return out[final_tiered.columns]

    if not b_fc.empty:
        pieces.append(_attach_meta(b_fc, "B"))
    if not c_fc.empty:
        pieces.append(_attach_meta(c_fc, "C"))
    if not new_fc.empty:
        pieces.append(_attach_meta(new_fc, "NEW"))

    final_tiered = pd.concat(pieces, ignore_index=True)
    # Output hygiene: non-negativity + PI monotonicity (0 <= lo <= pred <= hi).
    # tier_b ARIMA on a declining trend produced negative pred; bias-correction/rescale
    # occasionally broke pred<=hi. Negative/non-monotone values are invalid for a
    # procurement forecast.
    _pi_lo = [c for c in final_tiered.columns if c.startswith("pred_lo_")]
    _pi_hi = [c for c in final_tiered.columns if c.startswith("pred_hi_")]
    for _c in ["pred"] + _pi_lo + _pi_hi:
        final_tiered[_c] = final_tiered[_c].clip(lower=0)
    for _c in _pi_lo:
        final_tiered[_c] = final_tiered[[_c, "pred"]].min(axis=1)
    for _c in _pi_hi:
        final_tiered[_c] = final_tiered[[_c, "pred"]].max(axis=1)
    final_tiered.to_parquet(out_fc / "forecast_monthly_tiered.parquet", index=False)
    n_new = new_fc["unique_id"].nunique() if not new_fc.empty else 0
    print(f"  forecast_monthly_tiered.parquet: {len(final_tiered)} rows "
          f"(A={a_mask.sum()}, B={len(b_fc) if not b_fc.empty else 0}, "
          f"C={len(c_fc) if not c_fc.empty else 0}, NEW={len(new_fc)} rows / {n_new} SKU)")

    proc_cfg = cfg.get("procurement", {})
    lead = proc_cfg.get("lead_time_months", 6)
    sq = proc_cfg.get("safety_quantile", 0.80)
    order_method = proc_cfg.get("order_method", "quantile_of_sum")
    rec = build_recommendation(
        final_tiered, static, tiers, lead_time_months=lead, safety_quantile=sq,
        method=order_method,
        month_correlation=proc_cfg.get("month_correlation", 0.5),
        service_level=proc_cfg.get("service_level"),
    )
    write_recommendation_xlsx(rec, out_fc / "order_recommendation.xlsx")
    print(f"  order_recommendation.xlsx: {len(rec)} rows (lead={lead} months, method={order_method})")
    print(f"  TOP-10 orders by volume:")
    top10 = rec.head(10)[["tier", "item_id", "channel", "brand", "category", "recommended_order"]]
    print(top10.to_string(index=False))

    # report
    eval_ensemble["per_series"].to_csv(out_rep / "ensemble_per_series_metrics.csv", index=False, encoding="utf-8-sig")
    ensemble_cv.to_parquet(out_rep / "ensemble_cv.parquet", index=False)
    ensemble_cv.to_csv(out_rep / "ensemble_cv.csv", index=False, encoding="utf-8-sig")
    summary = {
        "horizon": horizon,
        "n_series": int(panel["unique_id"].nunique()),
        "median_wape": round(eval_ensemble["median_wape"], 3),
        "median_smape": round(eval_ensemble["median_smape"], 1),
        "aggregate_bias_median_abs": round(eval_ensemble["aggregate_bias_median_abs"], 2),
        "per_channel_bias": eval_ensemble.get("per_channel_bias", {}),
        "median_rmsse": round(scaled["median_rmsse"], 3),
        "wmean_rmsse": round(scaled["wmean_rmsse"], 3),
        "wspl": round(scaled["wspl"], 3),
        "wspl_upper": round(scaled.get("wspl_upper", float("nan")), 3),
        "spl_by_quantile": scaled["spl_by_quantile"],
        **pi_results,
    }
    import json
    with open(out_rep / "ensemble_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  Summary: {out_rep / 'ensemble_summary.json'}")

    # per-model reference table
    per_model_rows = []
    for m in mcols:
        try:
            r = evaluate_point(cv_all, m)
            per_model_rows.append({"model": m, "median_wape": r["median_wape"],
                                   "aggregate_bias_median_abs": r["aggregate_bias_median_abs"]})
        except Exception:
            pass
    per_model_df = pd.DataFrame(per_model_rows).set_index("model").sort_values("aggregate_bias_median_abs")

    # 10. HTML report
    step("10. HTML report")
    render_report(
        out_path=out_rep / "eval_report.html",
        cv_df=ensemble_cv,
        per_series=eval_ensemble["per_series"],
        summary=summary,
        classes=classes,
        panel=panel,
        forecast_df=final,
        static=static,
        per_model_summary=per_model_df,
        pi_info=pi_results,
    )

    step("DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--skip-ml", action="store_true")
    ap.add_argument("--skip-reconcile", action="store_true")
    ap.add_argument("--neural", action="store_true", help="add NeuralForecast (GPU) to ensemble")
    ap.add_argument("--ensemble-mode", type=str, default=None, help="override ensemble.mode: class|channel|channel_class|winner|weighted")
    ap.add_argument("--asof", type=str, default=None, help="clip history to date YYYY-MM-DD (honest backtest)")
    args = ap.parse_args()

    cfg = load_config()
    h = args.horizon or cfg["forecast"]["horizon"]
    if args.ensemble_mode:
        run._ensemble_mode_override = args.ensemble_mode
    run(horizon=h, skip_ml=args.skip_ml, skip_reconcile=args.skip_reconcile, use_neural=args.neural,
        asof=args.asof)
