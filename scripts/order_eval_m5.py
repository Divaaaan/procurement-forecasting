"""Order-level backtest on M5 California: legacy sum-of-quantiles vs
quantile-of-sum, replayed at two as-of origins against realized demand.

Prerequisites (see README):
  1. python pipeline.py --horizon 6 --asof 2015-05-31
     -> copy outputs/forecasts/forecast_monthly_tiered.parquet
        to outputs/backtests/tiered_asof_2015-05-31.parquet
  2. same for --asof 2015-11-30
  3. restore the full data/processed/monthly_panel.parquet (rerun the
     aggregation on full history) so the panel holds the realized actuals.

Run: python scripts/order_eval_m5.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.eval_recommendation import (  # noqa: E402
    rolling_order_eval,
    order_sum_of_quantiles,
    order_median_only,
    make_quantile_of_sum,
    print_report,
)

ROOT = Path(__file__).parents[1]
ORIGINS = {
    "2015-05-31": ROOT / "outputs/backtests/tiered_asof_2015-05-31.parquet",
    "2015-11-30": ROOT / "outputs/backtests/tiered_asof_2015-11-30.parquet",
}
PANEL = ROOT / "data/processed/monthly_panel.parquet"
SERVICE_LEVEL = {"A": 0.85, "B": 0.85, "C": 0.80, "NEW": 0.80}  # config.procurement

policies = {
    "median only (no safety stock)": order_median_only,
    "sum of quantiles (legacy)": order_sum_of_quantiles,
    "quantile of sum (rho=0.5, tiered service levels)": make_quantile_of_sum(
        rho=0.5, target_by_tier=SERVICE_LEVEL
    ),
}

for name, fn in policies.items():
    res = rolling_order_eval(ORIGINS, panel_path=PANEL, lead=6, order_fn=fn)
    print_report(res, title=name)
    print()
