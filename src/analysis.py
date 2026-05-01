"""
CEF Case Study — Part 1: Discount Analysis
Produces summary stats, distribution plots, persistence metrics, and factor regressions.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from statsmodels.tsa.stattools import acf

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# ── 1. Summary Statistics ────────────────────────────────────────────────────

def fund_level_stats(panel: pd.DataFrame) -> pd.DataFrame:
    grp = panel.groupby("ticker")["discount"]
    stats_df = grp.agg(
        mean="mean",
        median="median",
        std="std",
        p5=lambda x: x.quantile(0.05),
        p95=lambda x: x.quantile(0.95),
        min="min",
        max="max",
        obs="count",
    ).reset_index()
    meta_cols = panel[["ticker", "sponsor", "fund_category", "is_delisted"]].drop_duplicates("ticker")
    return stats_df.merge(meta_cols, on="ticker", how="left")


def sponsor_stats(fund_stats: pd.DataFrame) -> pd.DataFrame:
    grp = fund_stats.groupby("sponsor")
    out = grp.agg(
        n_funds=("ticker", "count"),
        median_discount=("median", "median"),
        mean_discount=("mean", "mean"),
        avg_std=("std", "mean"),
    ).reset_index().sort_values("median_discount")
    return out


def category_stats(fund_stats: pd.DataFrame) -> pd.DataFrame:
    grp = fund_stats.groupby("fund_category")
    out = grp.agg(
        n_funds=("ticker", "count"),
        median_discount=("median", "median"),
        mean_discount=("mean", "mean"),
        avg_std=("std", "mean"),
    ).reset_index().sort_values("median_discount")
    return out


def universe_time_series(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional median and std of discount each day."""
    ts = panel.groupby("date")["discount"].agg(
        median_discount="median",
        mean_discount="mean",
        std_discount="std",
        n_funds="count",
    ).reset_index()
    return ts


# ── 2. Volatility & Persistence ──────────────────────────────────────────────

def compute_rolling_zscore(panel: pd.DataFrame, window: int = 90) -> pd.DataFrame:
    """Add rolling z-score of discount per ticker (90-day lookback)."""
    def _zscore(s):
        rm = s.shift(1).rolling(window, min_periods=30).mean()
        rs = s.shift(1).rolling(window, min_periods=30).std()
        return (s - rm) / rs.clip(lower=1e-6)

    panel = panel.sort_values(["ticker", "date"])
    panel["discount_zscore"] = panel.groupby("ticker")["discount"].transform(_zscore)
    return panel


def halflife_per_fund(panel: pd.DataFrame) -> pd.DataFrame:
    """AR(1) half-life of discount mean reversion per fund."""
    records = []
    for ticker, grp in panel.sort_values("date").groupby("ticker"):
        d = grp["discount"].dropna()
        if len(d) < 60:
            continue
        delta = d.diff().dropna()
        lagged = d.shift(1).dropna()
        common = delta.index.intersection(lagged.index)
        if len(common) < 30:
            continue
        try:
            slope, _, _, _, _ = stats.linregress(lagged.loc[common], delta.loc[common])
            if -1 < slope < 0:
                hl = -np.log(2) / np.log(1 + slope)
                records.append({"ticker": ticker, "ar1_slope": slope, "half_life_days": hl})
        except Exception:
            pass
    return pd.DataFrame(records)


def autocorrelation_sample(panel: pd.DataFrame, tickers: list, nlags: int = 30) -> dict:
    """ACF values for a sample of tickers."""
    result = {}
    for t in tickers:
        d = panel[panel["ticker"] == t]["discount"].dropna()
        if len(d) >= nlags + 1:
            result[t] = acf(d, nlags=nlags, fft=True)
    return result


# ── 3. Cross-Fund & Market Relationships ─────────────────────────────────────

def discount_correlation_matrix(panel: pd.DataFrame, min_obs: int = 500,
                                 top_n: int = 50) -> pd.DataFrame:
    """Pivot discount changes to wide, compute correlation matrix for top-N liquid funds."""
    pivot = panel.pivot_table(index="date", columns="ticker", values="discount")
    obs = pivot.notna().sum()
    selected = obs.nlargest(top_n).index
    pivot = pivot[selected].dropna(thresh=int(top_n * 0.7))
    changes = pivot.diff()
    return changes.corr()


def pca_on_discounts(panel: pd.DataFrame, n_components: int = 5):
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer

    pivot = panel.pivot_table(index="date", columns="ticker", values="discount")
    min_coverage = max(10, int(pivot.shape[1] * 0.3))
    pivot = pivot.dropna(thresh=min_coverage)
    changes = pivot.diff().dropna(how="all")

    imp = SimpleImputer(strategy="median")
    X = imp.fit_transform(changes)

    pca = PCA(n_components=n_components)
    components = pca.fit_transform(X)
    pc_df = pd.DataFrame(
        components,
        index=changes.index,
        columns=[f"PC{i+1}" for i in range(n_components)],
    )
    return pc_df, pca.explained_variance_ratio_


def factor_regression(panel: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """
    OLS: weekly mean discount change ~ market factors.
    Returns coefficients and t-stats.
    """
    import statsmodels.api as sm

    weekly_discount = (
        panel.groupby("date")["discount"]
        .median()
        .resample("W").last()
        .diff()
        .dropna()
    )

    factor_weekly = factors.resample("W").last().diff().dropna()
    factor_cols = [c for c in ["SPY_ret", "AGG_ret", "VIX_chg", "TLT_ret", "credit_spread_chg"]
                   if c in factor_weekly.columns]

    common = weekly_discount.index.intersection(factor_weekly.index)
    y = weekly_discount.loc[common]
    X = sm.add_constant(factor_weekly.loc[common, factor_cols])

    model = sm.OLS(y, X).fit(cov_type="HC3")
    result = pd.DataFrame({
        "coef": model.params,
        "t_stat": model.tvalues,
        "p_value": model.pvalues,
    })
    result.attrs["r_squared"] = model.rsquared
    result.attrs["r_squared_adj"] = model.rsquared_adj
    return result


# ── 4. Chart Generators ───────────────────────────────────────────────────────

def plot_universe_discount_ts(ts: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ts["date"], y=ts["median_discount"] * 100,
        name="Median Discount (%)", line=dict(color="#1f77b4", width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=ts["date"],
        y=(ts["median_discount"] + ts["std_discount"]) * 100,
        name="+1 Std", line=dict(color="#aec7e8", width=0.8, dash="dot"),
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=ts["date"],
        y=(ts["median_discount"] - ts["std_discount"]) * 100,
        name="-1 Std", line=dict(color="#aec7e8", width=0.8, dash="dot"),
        fill="tonexty", fillcolor="rgba(174,199,232,0.2)", showlegend=False,
    ))
    # COVID drawdown shading
    fig.add_vrect(x0="2020-02-20", x1="2020-04-20", fillcolor="red",
                  opacity=0.08, line_width=0, annotation_text="COVID", annotation_position="top left")
    fig.add_hrect(y0=0, y1=0, line_color="black", line_width=0.5)
    fig.update_layout(
        title="CEF Universe Median Discount to NAV (2016–2024)",
        yaxis_title="Discount (%)",
        xaxis_title="Date",
        hovermode="x unified",
        height=450,
    )
    return fig


def plot_sponsor_boxplot(panel: pd.DataFrame, min_funds: int = 3) -> go.Figure:
    sponsor_counts = panel.groupby("sponsor")["ticker"].nunique()
    valid = sponsor_counts[sponsor_counts >= min_funds].index
    sub = panel[panel["sponsor"].isin(valid)].copy()
    # Compute median per sponsor for sorting
    order = sub.groupby("sponsor")["discount"].median().sort_values().index.tolist()

    fig = px.box(
        sub, x="sponsor", y="discount", category_orders={"sponsor": order},
        color="sponsor", labels={"discount": "Discount", "sponsor": "Sponsor"},
        title="Distribution of CEF Discounts by Sponsor",
    )
    fig.update_layout(showlegend=False, xaxis_tickangle=-45, height=500,
                      yaxis_tickformat=".0%")
    return fig


def plot_category_violin(panel: pd.DataFrame) -> go.Figure:
    order = panel.groupby("fund_category")["discount"].median().sort_values().index.tolist()
    fig = px.violin(
        panel, x="fund_category", y="discount",
        category_orders={"fund_category": order},
        box=True, points=False,
        title="Discount Distribution by Fund Category",
        labels={"discount": "Discount", "fund_category": "Category"},
    )
    fig.update_layout(xaxis_tickangle=-35, height=480, yaxis_tickformat=".0%")
    return fig


def plot_halflife_histogram(hl_df: pd.DataFrame) -> go.Figure:
    clipped = hl_df["half_life_days"].clip(upper=500)
    fig = px.histogram(
        clipped, nbins=60,
        title="Distribution of Discount Mean-Reversion Half-Lives (days)",
        labels={"value": "Half-Life (days)", "count": "# Funds"},
    )
    median_hl = clipped.median()
    fig.add_vline(x=median_hl, line_dash="dash", line_color="red",
                  annotation_text=f"Median: {median_hl:.0f}d", annotation_position="top right")
    fig.update_layout(showlegend=False, height=400)
    return fig


def plot_corr_heatmap(corr: pd.DataFrame) -> go.Figure:
    fig = px.imshow(
        corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        title="Discount Change Correlation Matrix (Top-50 Liquid Funds)",
    )
    fig.update_layout(height=700, coloraxis_colorbar_title="Corr")
    return fig


def plot_pca_explained(evr: np.ndarray) -> go.Figure:
    fig = go.Figure()
    x = [f"PC{i+1}" for i in range(len(evr))]
    fig.add_bar(x=x, y=evr * 100, name="Individual")
    fig.add_trace(go.Scatter(x=x, y=np.cumsum(evr) * 100, name="Cumulative",
                              line=dict(color="red")))
    fig.update_layout(title="PCA Explained Variance of Discount Changes",
                      yaxis_title="% Variance", height=380)
    return fig


def plot_factor_regression(reg_result: pd.DataFrame) -> go.Figure:
    sub = reg_result.drop(index="const", errors="ignore")
    colors = ["green" if v > 0 else "red" for v in sub["coef"]]
    fig = go.Figure(go.Bar(
        x=sub.index, y=sub["coef"],
        error_y=dict(type="data", array=sub["coef"].abs() / sub["t_stat"].abs()),
        marker_color=colors,
        text=sub["t_stat"].round(2).astype(str),
        textposition="outside",
    ))
    r2 = reg_result.attrs.get("r_squared", None)
    title = "Factor Regression: Weekly Discount Change"
    if r2 is not None:
        title += f" (R²={r2:.3f})"
    fig.update_layout(title=title, yaxis_title="Coefficient", height=420)
    return fig


def plot_pc1_vs_market(pc_df: pd.DataFrame, factors: pd.DataFrame) -> go.Figure:
    common = pc_df.index.intersection(factors.index)
    x = factors.loc[common, "VIX_chg"]
    y = pc_df.loc[common, "PC1"]
    fig = px.scatter(x=x, y=y, trendline="ols", opacity=0.4,
                     labels={"x": "VIX Daily Change", "y": "PC1 (Discount Factor)"},
                     title="PC1 of Discount Changes vs. VIX")
    fig.update_layout(height=400)
    return fig


# ── 5. Run All Analysis ──────────────────────────────────────────────────────

def run_analysis(panel: pd.DataFrame, factors: pd.DataFrame) -> dict:
    """Compute all analytics; return dict of {name: (dataframe|figure)}."""
    results = {}

    print("  Computing fund-level stats...")
    results["fund_stats"] = fund_level_stats(panel)
    results["sponsor_stats"] = sponsor_stats(results["fund_stats"])
    results["category_stats"] = category_stats(results["fund_stats"])
    results["universe_ts"] = universe_time_series(panel)

    print("  Computing half-lives...")
    results["halflife"] = halflife_per_fund(panel)

    print("  Computing correlation matrix...")
    results["corr_matrix"] = discount_correlation_matrix(panel, top_n=40)

    print("  Running PCA...")
    results["pca_df"], results["pca_evr"] = pca_on_discounts(panel)

    print("  Running factor regression...")
    results["factor_reg"] = factor_regression(panel, factors)

    print("  Building charts...")
    results["fig_ts"] = plot_universe_discount_ts(results["universe_ts"])
    results["fig_sponsor_box"] = plot_sponsor_boxplot(panel)
    results["fig_category_violin"] = plot_category_violin(panel)
    results["fig_halflife"] = plot_halflife_histogram(results["halflife"])
    results["fig_corr"] = plot_corr_heatmap(results["corr_matrix"])
    results["fig_pca"] = plot_pca_explained(results["pca_evr"])
    results["fig_factor_reg"] = plot_factor_regression(results["factor_reg"])
    results["fig_pc1_vix"] = plot_pc1_vs_market(results["pca_df"], factors)

    return results


if __name__ == "__main__":
    from data_loader import build_discount_panel
    from features import fetch_market_data, build_factor_returns

    panel = build_discount_panel()
    mkt = fetch_market_data()
    factors = build_factor_returns(mkt)

    results = run_analysis(panel, factors)

    print("\n=== Sponsor Stats ===")
    print(results["sponsor_stats"].to_string(index=False))
    print("\n=== Category Stats ===")
    print(results["category_stats"].to_string(index=False))
    print("\n=== Factor Regression ===")
    print(results["factor_reg"])
    print("\n=== Half-Life Summary ===")
    print(results["halflife"]["half_life_days"].describe())

    for name, fig in results.items():
        if hasattr(fig, "write_html"):
            fig.write_html(OUTPUT_DIR / f"{name}.html")

    print(f"\nCharts saved to {OUTPUT_DIR}")
