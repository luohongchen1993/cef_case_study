"""
Precompute all heavy results and cache to disk for fast Streamlit loading.
Run once: python src/precompute.py
"""

import sys
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data_loader import build_discount_panel
from features import fetch_market_data, build_factor_returns
from analysis import run_analysis, compute_rolling_zscore
from strategy import (
    compute_signals, compute_rolling_betas, run_backtest,
    equal_weight_cef_return, spy_return, compute_metrics,
)

OUTPUT_DIR = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

print("Step 1/5 — Loading panel...")
panel = build_discount_panel()

print("Step 2/5 — Fetching market data...")
mkt = fetch_market_data()
factors = build_factor_returns(mkt)

print("Step 3/5 — Running Part 1 analysis...")
results = run_analysis(panel, factors)
# Save dataframes
results["fund_stats"].to_pickle(OUTPUT_DIR / "fund_stats.pkl")
results["sponsor_stats"].to_pickle(OUTPUT_DIR / "sponsor_stats.pkl")
results["category_stats"].to_pickle(OUTPUT_DIR / "category_stats.pkl")
results["universe_ts"].to_pickle(OUTPUT_DIR / "universe_ts.pkl")
results["halflife"].to_pickle(OUTPUT_DIR / "halflife.pkl")
results["factor_reg"].to_pickle(OUTPUT_DIR / "factor_reg.pkl")
results["pca_df"].to_pickle(OUTPUT_DIR / "pca_df.pkl")
pd.Series(results["pca_evr"]).to_pickle(OUTPUT_DIR / "pca_evr.pkl")
results["corr_matrix"].to_pickle(OUTPUT_DIR / "corr_matrix.pkl")

print("Step 4/5 — Running backtest...")
panel_signals = compute_signals(panel)
panel_signals = compute_rolling_betas(panel_signals, mkt)
bt = run_backtest(panel_signals, mkt)
pnl_s = bt["pnl_series"]["pnl"]
n_pos = bt["pnl_series"]["n_positions"]
cef_bm = equal_weight_cef_return(panel).reindex(pnl_s.index).fillna(0)
spy_s = spy_return(mkt).reindex(pnl_s.index).fillna(0)

pnl_s.to_pickle(OUTPUT_DIR / "strategy_pnl.pkl")
n_pos.to_pickle(OUTPUT_DIR / "strategy_npos.pkl")
cef_bm.to_pickle(OUTPUT_DIR / "cef_bm_pnl.pkl")
spy_s.to_pickle(OUTPUT_DIR / "spy_pnl.pkl")

metrics = pd.concat([
    compute_metrics(pnl_s, "Discount Strategy"),
    compute_metrics(cef_bm, "EW CEF Benchmark"),
    compute_metrics(spy_s, "SPY"),
], axis=1).T
metrics.to_pickle(OUTPUT_DIR / "metrics.pkl")

# Save full panel (needed for fund deep-dive in app)
panel_signals.to_pickle(OUTPUT_DIR / "panel.pkl")
mkt.to_pickle(OUTPUT_DIR / "mkt.pkl")
factors.to_pickle(OUTPUT_DIR / "factors.pkl")

print("Step 5/5 — Done. All outputs saved to output/")
print(metrics.to_string(index=False))
