"""
CEF Case Study — Part 2: Beta-Hedged Discount Mean-Reversion Strategy
Backtests a signal derived from rolling discount z-scores with ETF hedges.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Category → Hedge ETF mapping ────────────────────────────────────────────
HEDGE_ETF = {
    "Equity": "SPY",
    "Municipal": "MUB",
    "High Yield": "HYG",
    "Investment Grade": "LQD",
    "Senior Loan / Floating Rate": "HYG",
    "MLP / Energy / Infrastructure": "SPY",
    "Real Estate": "SPY",
    "Global / International": "SPY",
    "Multi-Asset / Income": "AGG",
    "Other / Fixed Income": "AGG",
}


# ── Signal Generation ────────────────────────────────────────────────────────

def compute_signals(panel: pd.DataFrame, zscore_window: int = 90,
                    entry_z: float = -2.0, exit_z: float = -0.5) -> pd.DataFrame:
    """
    Add columns:
      discount_zscore : rolling z-score of discount (using past data only via shift(1))
      signal_long     : 1 when z < entry_z (discount unusually wide → buy)
      signal_short    : 1 when z > -entry_z (premium unusually wide → sell)
    """
    panel = panel.sort_values(["ticker", "date"]).copy()

    def _zscore(s, window):
        shifted = s.shift(1)
        rm = shifted.rolling(window, min_periods=30).mean()
        rs = shifted.rolling(window, min_periods=30).std().clip(lower=1e-6)
        return (s - rm) / rs

    panel["discount_zscore"] = panel.groupby("ticker")["discount"].transform(
        lambda s: _zscore(s, zscore_window)
    )
    panel["signal_long"] = (panel["discount_zscore"] < entry_z).astype(int)
    panel["signal_short"] = (panel["discount_zscore"] > -entry_z).astype(int)
    return panel


# ── Rolling Beta Computation ─────────────────────────────────────────────────

def compute_rolling_betas(panel: pd.DataFrame, mkt: pd.DataFrame,
                           window: int = 60) -> pd.DataFrame:
    """Rolling beta of CEF adjusted return vs. its hedge ETF."""
    panel = panel.sort_values(["ticker", "date"]).copy()

    # Log returns per fund
    panel["cef_ret"] = panel.groupby("ticker")["closeadj"].transform(
        lambda x: np.log(x / x.shift(1))
    )

    # Map category → hedge ETF
    panel["hedge_etf"] = panel["fund_category"].map(HEDGE_ETF).fillna("AGG")

    # Precompute log returns for each ETF
    for etf in HEDGE_ETF.values():
        if etf in mkt.columns:
            col = f"ret_{etf}"
            mkt[col] = np.log(mkt[etf] / mkt[etf].shift(1))

    # Rolling beta per (ticker, hedge_etf) group
    betas = []
    for (ticker, etf), grp in panel.groupby(["ticker", "hedge_etf"]):
        if etf not in mkt.columns:
            continue
        ret_col = f"ret_{etf}"
        etf_rets = mkt[ret_col].reindex(grp["date"].values)
        cef_rets = grp.set_index("date")["cef_ret"]

        df_tmp = pd.DataFrame({"cef": cef_rets, "etf": etf_rets}).dropna()
        dates_arr = grp["date"].values
        if len(df_tmp) < window:
            beta_vals = np.ones(len(dates_arr))
        else:
            cov = df_tmp["cef"].rolling(window, min_periods=30).cov(df_tmp["etf"])
            var = df_tmp["etf"].rolling(window, min_periods=30).var().clip(lower=1e-8)
            beta_series = (cov / var).fillna(1.0)
            # Map back to original dates array
            beta_map = beta_series.to_dict()
            beta_vals = np.array([beta_map.get(d, 1.0) for d in dates_arr])

        betas.append(pd.DataFrame({"ticker": ticker, "date": dates_arr, "beta": beta_vals}))

    if not betas:
        panel["beta"] = 1.0
        return panel

    beta_df = pd.concat(betas, ignore_index=True)
    panel = panel.merge(beta_df, on=["ticker", "date"], how="left")
    panel["beta"] = panel["beta"].fillna(1.0)
    return panel


# ── Backtest Engine ──────────────────────────────────────────────────────────

def run_backtest(panel: pd.DataFrame, mkt: pd.DataFrame,
                 max_positions: int = 20,
                 max_hold_days: int = 60,
                 entry_z: float = -2.0,
                 exit_z: float = -0.5,
                 tcost_bps: float = 5.0,
                 position_size: float = 0.05) -> dict:
    """
    Event-driven daily backtest.

    Returns dict with:
      pnl_series  : daily P&L series (indexed by date)
      trades      : DataFrame of all trades
      positions   : open positions at any given time
    """
    dates = sorted(panel["date"].unique())
    panel_idx = panel.set_index(["date", "ticker"])

    # ETF return lookup
    etf_rets = {}
    for etf in set(HEDGE_ETF.values()):
        if etf in mkt.columns:
            etf_rets[etf] = np.log(mkt[etf] / mkt[etf].shift(1)).fillna(0)

    # State
    open_positions = {}  # ticker → {entry_date, entry_price, entry_nav, side, etf, beta, entry_day_idx}
    daily_pnl = []
    trade_log = []
    tcost = tcost_bps / 10000

    for day_idx, date in enumerate(dates):
        if date not in panel_idx.index.get_level_values(0):
            continue

        day_data = panel_idx.loc[date]

        # ── Step 1: Mark-to-market open positions ──
        day_gross = 0.0
        to_close = []

        for ticker, pos in open_positions.items():
            if ticker not in day_data.index:
                continue
            row = day_data.loc[ticker]
            cef_ret = np.log(row["closeadj"] / pos["prev_adj_price"]) if pos["prev_adj_price"] > 0 else 0
            etf_name = pos["etf"]
            etf_ret = etf_rets.get(etf_name, pd.Series(0.0, index=[date])).get(date, 0.0)
            beta = pos["beta"]

            side = pos["side"]  # +1 long, -1 short
            gross = side * cef_ret - side * beta * etf_ret

            # Borrow cost for short positions
            if side == -1:
                fee_raw = row["fee_rate"] if "fee_rate" in row.index else 0.0
                fee_scalar = float(fee_raw) if isinstance(fee_raw, (int, float)) and not np.isnan(fee_raw) else 0.0
                gross -= (fee_scalar / 100) / 365

            day_gross += gross * position_size
            pos["prev_adj_price"] = row["closeadj"]

            # Check exit conditions
            hold_days = day_idx - pos["entry_day_idx"]
            zscore = row.get("discount_zscore", np.nan)
            should_exit = (
                hold_days >= max_hold_days
                or (side == 1 and not np.isnan(zscore) and zscore >= exit_z)
                or (side == -1 and not np.isnan(zscore) and zscore <= -exit_z)
            )
            if should_exit:
                to_close.append(ticker)
                gross -= tcost  # exit cost
                trade_log.append({
                    "ticker": ticker, "entry_date": pos["entry_date"],
                    "exit_date": date, "side": side,
                    "hold_days": hold_days,
                })

        for t in to_close:
            del open_positions[t]

        # ── Step 2: Open new positions ──
        n_slots = max_positions - len(open_positions)
        if n_slots > 0:
            # Candidates: strongest long signals not already held
            candidates_long = day_data[
                (day_data["signal_long"] == 1) & (~day_data.index.isin(open_positions))
            ].sort_values("discount_zscore")

            # Short candidates
            candidates_short = day_data[
                (day_data["signal_short"] == 1) & (~day_data.index.isin(open_positions))
                & (day_data["available_shares"].fillna(1) > 0)
            ].sort_values("discount_zscore", ascending=False)

            new_entries = []
            for _, row in candidates_long.head(max(1, n_slots // 2)).iterrows():
                new_entries.append((row, 1))
            for _, row in candidates_short.head(max(0, n_slots - len(new_entries))).iterrows():
                new_entries.append((row, -1))

            for row, side in new_entries:
                ticker = row.name if isinstance(row.name, str) else row.name
                open_positions[ticker] = {
                    "entry_date": date,
                    "entry_day_idx": day_idx,
                    "prev_adj_price": row["closeadj"],
                    "side": side,
                    "etf": row.get("hedge_etf", "AGG"),
                    "beta": row.get("beta", 1.0),
                }
                day_gross -= tcost  # entry cost

        daily_pnl.append({"date": date, "pnl": day_gross,
                           "n_positions": len(open_positions)})

    pnl_df = pd.DataFrame(daily_pnl).set_index("date")
    trade_df = pd.DataFrame(trade_log) if trade_log else pd.DataFrame()
    return {"pnl_series": pnl_df, "trades": trade_df}


# ── Benchmarks ───────────────────────────────────────────────────────────────

def equal_weight_cef_return(panel: pd.DataFrame) -> pd.Series:
    """Daily equal-weight return of all CEFs (long-only benchmark)."""
    rets = (
        panel.sort_values(["ticker", "date"])
        .assign(ret=lambda df: df.groupby("ticker")["closeadj"].transform(
            lambda x: np.log(x / x.shift(1))
        ))
        .groupby("date")["ret"]
        .mean()
    )
    return rets


def spy_return(mkt: pd.DataFrame) -> pd.Series:
    return np.log(mkt["SPY"] / mkt["SPY"].shift(1)).fillna(0)


# ── Performance Metrics ───────────────────────────────────────────────────────

def compute_metrics(pnl: pd.Series, label: str = "Strategy") -> pd.Series:
    pnl = pnl.dropna()
    cumret = (1 + pnl).cumprod()
    total_ret = cumret.iloc[-1] - 1
    n_years = len(pnl) / 252
    cagr = (1 + total_ret) ** (1 / n_years) - 1
    sharpe = pnl.mean() / pnl.std() * np.sqrt(252) if pnl.std() > 0 else 0
    downside = pnl[pnl < 0].std()
    sortino = pnl.mean() / downside * np.sqrt(252) if downside > 0 else 0
    roll_max = cumret.cummax()
    drawdown = (cumret - roll_max) / roll_max
    max_dd = drawdown.min()
    calmar = cagr / abs(max_dd) if max_dd != 0 else 0
    monthly = pnl.resample("ME").sum()
    win_rate = (monthly > 0).mean()

    return pd.Series({
        "Label": label,
        "Total Return": f"{total_ret:.1%}",
        "CAGR": f"{cagr:.1%}",
        "Sharpe": f"{sharpe:.2f}",
        "Sortino": f"{sortino:.2f}",
        "Max Drawdown": f"{max_dd:.1%}",
        "Calmar": f"{calmar:.2f}",
        "Monthly Win Rate": f"{win_rate:.1%}",
    })


# ── Charts ────────────────────────────────────────────────────────────────────

def plot_equity_curves(strategy_pnl: pd.Series, cef_bm: pd.Series,
                        spy_ret: pd.Series) -> go.Figure:
    def cumret(s):
        return (1 + s.reindex(strategy_pnl.index).fillna(0)).cumprod()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=strategy_pnl.index, y=cumret(strategy_pnl),
        name="Discount Strategy", line=dict(color="#2ca02c", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=strategy_pnl.index, y=cumret(cef_bm),
        name="EW CEF Benchmark", line=dict(color="#1f77b4", width=1.5, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=strategy_pnl.index, y=cumret(spy_ret),
        name="SPY", line=dict(color="#d62728", width=1.5, dash="dot"),
    ))
    fig.add_vrect(x0="2020-02-20", x1="2020-04-20", fillcolor="red",
                  opacity=0.07, line_width=0)
    fig.update_layout(
        title="Cumulative Returns: Discount Strategy vs. Benchmarks",
        yaxis_title="Cumulative Return (1 = Starting NAV)",
        hovermode="x unified", height=480,
    )
    return fig


def plot_drawdown(strategy_pnl: pd.Series) -> go.Figure:
    cumret = (1 + strategy_pnl).cumprod()
    roll_max = cumret.cummax()
    dd = (cumret - roll_max) / roll_max
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dd.index, y=dd * 100,
        fill="tozeroy", fillcolor="rgba(214,39,40,0.25)",
        line=dict(color="#d62728", width=1),
        name="Drawdown",
    ))
    fig.update_layout(
        title="Strategy Drawdown (%)",
        yaxis_title="Drawdown (%)",
        height=300,
    )
    return fig


def plot_monthly_returns(pnl: pd.Series, label: str = "Strategy") -> go.Figure:
    monthly = pnl.resample("ME").sum() * 100
    colors = ["green" if v >= 0 else "red" for v in monthly]
    fig = go.Figure(go.Bar(
        x=monthly.index, y=monthly.values,
        marker_color=colors, name=label,
    ))
    fig.update_layout(
        title=f"Monthly Returns — {label} (%)",
        yaxis_title="Return (%)", height=350,
    )
    return fig


def plot_rolling_sharpe(pnl: pd.Series, window: int = 126) -> go.Figure:
    rs = pnl.rolling(window).mean() / pnl.rolling(window).std() * np.sqrt(252)
    fig = go.Figure(go.Scatter(x=rs.index, y=rs, line=dict(color="#9467bd")))
    fig.add_hline(y=0, line_dash="dash", line_color="black")
    fig.update_layout(
        title=f"Rolling {window}-Day Sharpe Ratio",
        yaxis_title="Sharpe", height=320,
    )
    return fig


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from data_loader import build_discount_panel
    from features import fetch_market_data, build_factor_returns

    print("Loading data...")
    panel = build_discount_panel()
    mkt = fetch_market_data()

    print("Computing signals...")
    panel = compute_signals(panel)

    print("Computing rolling betas...")
    panel = compute_rolling_betas(panel, mkt)

    print("Running backtest...")
    bt = run_backtest(panel, mkt)
    pnl_s = bt["pnl_series"]["pnl"]

    cef_bm = equal_weight_cef_return(panel).reindex(pnl_s.index).fillna(0)
    spy_s = spy_return(mkt).reindex(pnl_s.index).fillna(0)

    strat_m = compute_metrics(pnl_s, "Discount Strategy")
    cef_m = compute_metrics(cef_bm, "EW CEF Benchmark")
    spy_m = compute_metrics(spy_s, "SPY")

    print("\n=== Performance Metrics ===")
    print(pd.concat([strat_m, cef_m, spy_m], axis=1).T.to_string(index=False))

    print("\nSaving charts...")
    fig_equity = plot_equity_curves(pnl_s, cef_bm, spy_s)
    fig_dd = plot_drawdown(pnl_s)
    fig_monthly = plot_monthly_returns(pnl_s)
    fig_rs = plot_rolling_sharpe(pnl_s)

    fig_equity.write_html(OUTPUT_DIR / "fig_strategy_equity.html")
    fig_dd.write_html(OUTPUT_DIR / "fig_strategy_drawdown.html")
    fig_monthly.write_html(OUTPUT_DIR / "fig_strategy_monthly.html")
    fig_rs.write_html(OUTPUT_DIR / "fig_strategy_sharpe.html")
    print(f"Charts saved to {OUTPUT_DIR}")
