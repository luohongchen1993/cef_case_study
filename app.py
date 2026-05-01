"""
CEF Case Study — Streamlit Dashboard
Run: streamlit run app.py
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

OUTPUT_DIR = Path(__file__).parent / "output"

st.set_page_config(
    page_title="CEF Discount Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Data Loading ──────────────────────────────────────────────────────────────

@st.cache_data
def load_precomputed():
    return {
        "panel":         pd.read_pickle(OUTPUT_DIR / "panel.pkl"),
        "fund_stats":    pd.read_pickle(OUTPUT_DIR / "fund_stats.pkl"),
        "sponsor_stats": pd.read_pickle(OUTPUT_DIR / "sponsor_stats.pkl"),
        "category_stats":pd.read_pickle(OUTPUT_DIR / "category_stats.pkl"),
        "universe_ts":   pd.read_pickle(OUTPUT_DIR / "universe_ts.pkl"),
        "halflife":      pd.read_pickle(OUTPUT_DIR / "halflife.pkl"),
        "factor_reg":    pd.read_pickle(OUTPUT_DIR / "factor_reg.pkl"),
        "pca_df":        pd.read_pickle(OUTPUT_DIR / "pca_df.pkl"),
        "pca_evr":       pd.read_pickle(OUTPUT_DIR / "pca_evr.pkl"),
        "corr_matrix":   pd.read_pickle(OUTPUT_DIR / "corr_matrix.pkl"),
        "mkt":           pd.read_pickle(OUTPUT_DIR / "mkt.pkl"),
        "factors":       pd.read_pickle(OUTPUT_DIR / "factors.pkl"),
        "strategy_pnl":  pd.read_pickle(OUTPUT_DIR / "strategy_pnl.pkl"),
        "strategy_npos": pd.read_pickle(OUTPUT_DIR / "strategy_npos.pkl"),
        "cef_bm_pnl":    pd.read_pickle(OUTPUT_DIR / "cef_bm_pnl.pkl"),
        "spy_pnl":       pd.read_pickle(OUTPUT_DIR / "spy_pnl.pkl"),
        "metrics":       pd.read_pickle(OUTPUT_DIR / "metrics.pkl"),
    }


# ── Sidebar ───────────────────────────────────────────────────────────────────

st.sidebar.title("CEF Discount Analysis")
page = st.sidebar.radio(
    "Navigate",
    ["Universe Overview", "Fund Deep Dive", "Factor Analysis", "Strategy Backtest"],
)

data = load_precomputed()
panel = data["panel"]
universe_ts = data["universe_ts"]

# ── Page 1: Universe Overview ─────────────────────────────────────────────────

if page == "Universe Overview":
    st.title("CEF Universe — Discount Overview")
    st.markdown(
        """
        Daily discounts computed as **(Market Price − NAV) / NAV** across 602 CEFs from 2016–2024.
        NAVs are integer-rounded (database precision), so z-scores are used for signal generation.
        """
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Funds", f"{panel['ticker'].nunique():,}")
    col2.metric("Observations", f"{len(panel):,}")
    col3.metric("Median Discount", f"{panel['discount'].median():.1%}")
    col4.metric("Date Range", f"2016 – 2024")

    st.subheader("Median Universe Discount Over Time")
    ts = universe_ts.copy()
    ts["date"] = pd.to_datetime(ts["date"])
    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(
        x=ts["date"], y=ts["median_discount"] * 100,
        name="Median Discount (%)", line=dict(color="#1f77b4", width=1.5),
    ))
    upper = (ts["median_discount"] + ts["std_discount"]) * 100
    lower = (ts["median_discount"] - ts["std_discount"]) * 100
    fig_ts.add_trace(go.Scatter(x=ts["date"], y=upper, showlegend=False,
                                 line=dict(width=0)))
    fig_ts.add_trace(go.Scatter(x=ts["date"], y=lower, showlegend=False,
                                 fill="tonexty", fillcolor="rgba(31,119,180,0.15)",
                                 line=dict(width=0), name="±1 Std Band"))
    fig_ts.add_vrect(x0="2020-02-20", x1="2020-04-20", fillcolor="red",
                      opacity=0.08, line_width=0, annotation_text="COVID",
                      annotation_position="top left")
    fig_ts.update_layout(yaxis_title="Discount (%)", hovermode="x unified", height=400)
    st.plotly_chart(fig_ts, use_container_width=True)

    st.subheader("Discount Distribution by Sponsor")
    sponsor_stats = data["sponsor_stats"].copy()
    min_funds = st.slider("Minimum funds per sponsor", 1, 10, 3)
    valid_sponsors = sponsor_stats[sponsor_stats["n_funds"] >= min_funds]["sponsor"]
    sub = panel[panel["sponsor"].isin(valid_sponsors)]
    order = sub.groupby("sponsor")["discount"].median().sort_values().index.tolist()
    fig_box = px.box(
        sub, x="sponsor", y="discount",
        category_orders={"sponsor": order}, color="sponsor",
        labels={"discount": "Discount", "sponsor": "Sponsor"},
    )
    fig_box.update_layout(showlegend=False, xaxis_tickangle=-45, height=500,
                           yaxis_tickformat=".0%")
    st.plotly_chart(fig_box, use_container_width=True)

    st.subheader("Discount Distribution by Category")
    order_cat = panel.groupby("fund_category")["discount"].median().sort_values().index.tolist()
    fig_violin = px.violin(
        panel, x="fund_category", y="discount",
        category_orders={"fund_category": order_cat},
        box=True, points=False,
        labels={"discount": "Discount", "fund_category": "Category"},
    )
    fig_violin.update_layout(xaxis_tickangle=-35, height=450, yaxis_tickformat=".0%")
    st.plotly_chart(fig_violin, use_container_width=True)

    st.subheader("Sponsor Summary Table")
    disp = sponsor_stats[sponsor_stats["n_funds"] >= min_funds].copy()
    disp["median_discount"] = disp["median_discount"].map("{:.1%}".format)
    disp["mean_discount"] = disp["mean_discount"].map("{:.1%}".format)
    disp["avg_std"] = disp["avg_std"].map("{:.1%}".format)
    disp.columns = ["Sponsor", "# Funds", "Median Discount", "Mean Discount", "Avg Std"]
    st.dataframe(disp, use_container_width=True, hide_index=True)


# ── Page 2: Fund Deep Dive ────────────────────────────────────────────────────

elif page == "Fund Deep Dive":
    st.title("Fund Deep Dive")

    # Selector
    tickers = sorted(panel["ticker"].unique())
    ticker = st.selectbox("Select Fund", tickers, index=tickers.index("NZF") if "NZF" in tickers else 0)

    fund_data = panel[panel["ticker"] == ticker].sort_values("date")
    fund_name = fund_data.iloc[0]["ticker"] if "name" not in fund_data.columns else fund_data.iloc[0].get("name", ticker)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Sponsor", fund_data.iloc[-1]["sponsor"])
    col2.metric("Category", fund_data.iloc[-1]["fund_category"])
    col3.metric("Median Discount", f"{fund_data['discount'].median():.1%}")
    col4.metric("Discount Std", f"{fund_data['discount'].std():.1%}")

    st.subheader(f"Discount History — {ticker}")
    fig_d = go.Figure()
    fig_d.add_trace(go.Scatter(
        x=fund_data["date"], y=fund_data["discount"] * 100,
        name="Discount", line=dict(color="#1f77b4"),
    ))
    if "discount_zscore" in fund_data.columns:
        fig_d.add_trace(go.Scatter(
            x=fund_data["date"], y=fund_data["discount_zscore"],
            name="Z-Score", line=dict(color="orange", dash="dash"),
            yaxis="y2",
        ))
    fig_d.add_hline(y=0, line_dash="dash", line_color="black", line_width=0.5)
    fig_d.update_layout(
        yaxis=dict(title="Discount (%)"),
        yaxis2=dict(title="Z-Score", overlaying="y", side="right"),
        height=380, hovermode="x unified",
    )
    st.plotly_chart(fig_d, use_container_width=True)

    if "fee_rate" in fund_data.columns and fund_data["fee_rate"].notna().any():
        st.subheader("Borrow Fee Rate & Availability")
        fig_b = go.Figure()
        fig_b.add_trace(go.Scatter(
            x=fund_data["date"], y=fund_data["fee_rate"],
            name="Borrow Fee Rate (%)", line=dict(color="red"),
        ))
        if "available_shares" in fund_data.columns:
            fig_b.add_trace(go.Scatter(
                x=fund_data["date"], y=fund_data["available_shares"] / 1e6,
                name="Available (M shares)", line=dict(color="green"),
                yaxis="y2",
            ))
        fig_b.update_layout(
            yaxis=dict(title="Fee Rate (%)"),
            yaxis2=dict(title="Available Shares (M)", overlaying="y", side="right"),
            height=320, hovermode="x unified",
        )
        st.plotly_chart(fig_b, use_container_width=True)

    st.subheader("Price vs. NAV")
    fig_pn = go.Figure()
    fig_pn.add_trace(go.Scatter(x=fund_data["date"], y=fund_data["close"],
                                 name="Market Price", line=dict(color="#1f77b4")))
    fig_pn.add_trace(go.Scatter(x=fund_data["date"], y=fund_data["nav"],
                                 name="NAV", line=dict(color="#ff7f0e", dash="dash")))
    fig_pn.update_layout(yaxis_title="Price ($)", height=320, hovermode="x unified")
    st.plotly_chart(fig_pn, use_container_width=True)

    # Cross-section snapshot
    st.subheader("Cross-Section Snapshot — All Funds Today")
    latest_date = panel["date"].max()
    latest = panel[panel["date"] == latest_date][["ticker", "sponsor", "fund_category",
                                                   "discount", "discount_zscore"]].copy()
    latest = latest.sort_values("discount")
    latest["discount"] = latest["discount"].map("{:.1%}".format)
    if "discount_zscore" in latest.columns:
        latest["discount_zscore"] = latest["discount_zscore"].map("{:.2f}".format)
    st.dataframe(latest, use_container_width=True, hide_index=True)


# ── Page 3: Factor Analysis ───────────────────────────────────────────────────

elif page == "Factor Analysis":
    st.title("Factor Analysis — What Drives CEF Discounts?")

    # Persistence
    st.subheader("Half-Life of Discount Mean Reversion")
    hl = data["halflife"]
    clipped = hl["half_life_days"].clip(upper=365)
    fig_hl = px.histogram(clipped, nbins=60,
                           labels={"value": "Half-Life (days)", "count": "# Funds"})
    med_hl = clipped.median()
    fig_hl.add_vline(x=med_hl, line_dash="dash", line_color="red",
                      annotation_text=f"Median: {med_hl:.0f}d",
                      annotation_position="top right")
    fig_hl.update_layout(showlegend=False, height=380)
    st.plotly_chart(fig_hl, use_container_width=True)
    st.caption(
        f"Median discount half-life: **{med_hl:.0f} days**. "
        "Based on AR(1) regression of Δdiscount on lagged discount per fund."
    )

    # PCA
    st.subheader("PCA — Common Factors in Discount Changes")
    evr = data["pca_evr"].values if hasattr(data["pca_evr"], "values") else np.array(data["pca_evr"])
    x_labels = [f"PC{i+1}" for i in range(len(evr))]
    fig_pca = go.Figure()
    fig_pca.add_bar(x=x_labels, y=evr * 100, name="Individual")
    fig_pca.add_trace(go.Scatter(x=x_labels, y=np.cumsum(evr) * 100,
                                  name="Cumulative", line=dict(color="red")))
    fig_pca.update_layout(yaxis_title="% Variance", height=360)
    st.plotly_chart(fig_pca, use_container_width=True)

    # PC1 vs VIX
    st.subheader("PC1 (Market Discount Factor) vs. VIX")
    pca_df = data["pca_df"]
    mkt = data["mkt"]
    common = pca_df.index.intersection(mkt.index)
    if len(common) > 10:
        vix_chg = mkt.loc[common, "VIX"].diff().dropna()
        pc1 = pca_df.loc[vix_chg.index, "PC1"]
        fig_pc1 = px.scatter(
            x=vix_chg, y=pc1,
            trendline="ols", opacity=0.4,
            labels={"x": "VIX Daily Change", "y": "PC1 Score"},
        )
        fig_pc1.update_layout(height=380)
        st.plotly_chart(fig_pc1, use_container_width=True)

    # Factor regression
    st.subheader("Factor Regression: Weekly Discount Change")
    reg = data["factor_reg"].copy()
    r2 = reg.attrs.get("r_squared", None)
    if r2:
        st.caption(f"OLS regression, R² = {r2:.3f}. Newey-West standard errors.")
    reg_disp = reg.copy()
    reg_disp["coef"] = reg_disp["coef"].map("{:.4f}".format)
    reg_disp["t_stat"] = reg_disp["t_stat"].map("{:.2f}".format)
    reg_disp["p_value"] = reg_disp["p_value"].map("{:.3f}".format)
    reg_disp.index.name = "Factor"
    st.dataframe(reg_disp.reset_index(), use_container_width=True, hide_index=True)

    sub = reg.drop(index="const", errors="ignore")
    colors = ["green" if v > 0 else "red" for v in sub["coef"]]
    fig_reg = go.Figure(go.Bar(
        x=sub.index, y=sub["coef"], marker_color=colors,
        text=sub["t_stat"].round(2).astype(str), textposition="outside",
    ))
    title = "Factor Regression Coefficients"
    if r2:
        title += f" (R²={r2:.3f})"
    fig_reg.update_layout(title=title, yaxis_title="Coefficient", height=400)
    st.plotly_chart(fig_reg, use_container_width=True)

    # Correlation heatmap (sample)
    st.subheader("Discount Change Correlation — Top 40 Liquid Funds")
    corr = data["corr_matrix"]
    fig_corr = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    fig_corr.update_layout(height=650)
    st.plotly_chart(fig_corr, use_container_width=True)


# ── Page 4: Strategy Backtest ─────────────────────────────────────────────────

elif page == "Strategy Backtest":
    st.title("Strategy Backtest — Beta-Hedged Discount Mean Reversion")

    st.markdown("""
    **Strategy:** Long CEFs with unusually wide discounts (z-score < -2), short unusually expensive ones
    (z-score > +2). Each position is hedged with a category-appropriate ETF (SPY / AGG / MUB / HYG)
    using a 60-day rolling beta. Borrow costs deducted for short positions. 5bps round-trip transaction costs.

    **NAV note:** NAV data has integer precision (rounded to nearest \\$1). Strategy therefore uses
    *relative* z-scores (discount vs. each fund's own history) rather than absolute discount thresholds,
    which are unreliable due to rounding noise.
    """)

    pnl_s = data["strategy_pnl"]
    cef_bm = data["cef_bm_pnl"]
    spy_s = data["spy_pnl"]
    metrics = data["metrics"]

    # Metrics table
    st.subheader("Performance Metrics")
    st.dataframe(metrics, use_container_width=True, hide_index=True)

    # Equity curve
    st.subheader("Cumulative Returns")
    def cumret(s):
        return (1 + s.reindex(pnl_s.index).fillna(0)).cumprod()

    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(x=pnl_s.index, y=cumret(pnl_s),
                                 name="Discount Strategy", line=dict(color="#2ca02c", width=2)))
    fig_eq.add_trace(go.Scatter(x=pnl_s.index, y=cumret(cef_bm),
                                 name="EW CEF Benchmark", line=dict(color="#1f77b4", width=1.5, dash="dash")))
    fig_eq.add_trace(go.Scatter(x=pnl_s.index, y=cumret(spy_s),
                                 name="SPY", line=dict(color="#d62728", width=1.5, dash="dot")))
    fig_eq.add_vrect(x0="2020-02-20", x1="2020-04-20", fillcolor="red",
                      opacity=0.07, line_width=0, annotation_text="COVID",
                      annotation_position="top left")
    fig_eq.update_layout(hovermode="x unified", height=450,
                          yaxis_title="Cumulative Return")
    st.plotly_chart(fig_eq, use_container_width=True)

    # Drawdown
    st.subheader("Drawdown")
    cr = (1 + pnl_s).cumprod()
    dd = (cr - cr.cummax()) / cr.cummax()
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=dd.index, y=dd * 100, fill="tozeroy",
                                 fillcolor="rgba(214,39,40,0.2)",
                                 line=dict(color="#d62728", width=1), name="Drawdown"))
    fig_dd.update_layout(yaxis_title="Drawdown (%)", height=280)
    st.plotly_chart(fig_dd, use_container_width=True)

    # Monthly returns
    st.subheader("Monthly Returns (%)")
    monthly = pnl_s.resample("ME").sum() * 100
    colors = ["green" if v >= 0 else "red" for v in monthly]
    fig_mon = go.Figure(go.Bar(x=monthly.index, y=monthly.values,
                                marker_color=colors, name="Monthly Return"))
    fig_mon.update_layout(yaxis_title="Return (%)", height=320)
    st.plotly_chart(fig_mon, use_container_width=True)

    # Rolling Sharpe
    st.subheader("Rolling 6-Month Sharpe Ratio")
    rs = pnl_s.rolling(126).mean() / pnl_s.rolling(126).std() * np.sqrt(252)
    fig_rs = go.Figure(go.Scatter(x=rs.index, y=rs, line=dict(color="#9467bd")))
    fig_rs.add_hline(y=0, line_dash="dash", line_color="black")
    fig_rs.update_layout(yaxis_title="Sharpe", height=300)
    st.plotly_chart(fig_rs, use_container_width=True)

    # Positions over time
    st.subheader("Number of Open Positions")
    npos = data["strategy_npos"]
    fig_np = go.Figure(go.Scatter(x=npos.index, y=npos, fill="tozeroy",
                                   fillcolor="rgba(148,103,189,0.25)",
                                   line=dict(color="#9467bd")))
    fig_np.update_layout(yaxis_title="# Positions", height=260)
    st.plotly_chart(fig_np, use_container_width=True)

    st.subheader("Key Risks & Catalysts")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Risks**
        - **NAV staleness**: NAVs reported weekly or with lag; rounding limits signal precision
        - **Discount persistence**: During stress (Mar 2020), discounts widen sharply and can persist
        - **Borrow squeezes**: Short recall or fee spike can impair short positions
        - **Liquidity**: CEF bid-ask spreads wide; market impact matters at scale
        - **Sponsor/fund events**: Rights offerings, tender offers, mergers create gap risk
        - **Rate sensitivity**: Leveraged bond CEFs react sharply to rate moves
        """)
    with col2:
        st.markdown("""
        **Catalysts — Upside**
        - Activist campaigns & tender offers at/near NAV (immediate re-rating)
        - Fund mergers (discount collapses on announcement)
        - Distribution increases driving retail demand
        - Deleveraging as credit spreads tighten

        **Catalysts — Downside**
        - Credit/liquidity dislocation (discounts blow out)
        - Distribution cuts reducing investor demand
        - Fund liquidation below NAV (permanent impairment)
        - Rights offerings at discount (dilutive)
        """)
