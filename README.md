# Mangrove CEF Case Study

Analysis of Closed-End Fund (CEF) discounts to NAV using a proprietary dataset of ~600 funds from 2016–2024, plus a beta-hedged discount mean-reversion trading strategy.

## Results

**For analysis results and charts, please refer to:**
- **`case_study.ipynb`** — full walkthrough of the analysis with inline charts and commentary
- **`strategy_explanation.md`** — detailed explanation of the trading strategy and backtest results
- **`CEF Discount Analysis.pdf`** — PDF report with key plots and results exported from the analysis

## Setup

```bash
pip install -r requirements.txt

# Precompute all analytics (run once — takes ~2 min)
python src/precompute.py

# Launch the interactive dashboard
streamlit run app.py
```

## Project Structure

```
├── src/
│   ├── data_loader.py      # Load pkl files, build discount panel
│   ├── features.py         # Market data via yfinance, factor construction
│   ├── analysis.py         # Part 1: discount analytics and charts
│   ├── strategy.py         # Part 2: backtest engine and metrics
│   └── precompute.py       # Run all heavy computation, cache to output/
├── app.py                  # Streamlit 4-page dashboard
├── case_study.ipynb        # Analysis notebook with results and commentary
├── strategy_explanation.md
└── requirements.txt
```

## Data

The raw data was sourced from a proprietary MySQL database and downloaded locally as pkl files
prior to analysis. **These files are not included in the repository.** The four pkl files
expected by the code are:

| File | Contents |
|---|---|
| `prices.pkl` | Daily OHLC + volume for 627 CEFs, 2016–2024 |
| `navs.pkl` | Daily NAV per share (integer-rounded to nearest $1) |
| `meta.pkl` | Fund metadata (name, exchange, delisting status) |
| `borrow.pkl` | Intraday short borrow cost and share availability |

To reproduce the analysis, place these pkl files in the project root before running `src/precompute.py`.

**NAV precision note:** NAVs are stored as integers (rounded to nearest $1). Discount z-scores
(relative to each fund's own history) are used for signal generation rather than absolute levels.

## Strategy Summary

- **Signal:** 90-day rolling z-score of discount per fund
- **Entry:** Long when z < −2, short when z > +2
- **Exit:** z reverts toward 0, or 60-day max hold
- **Hedge:** Category-appropriate ETF (SPY / AGG / MUB / HYG) via 60-day rolling beta
- **Costs:** 5bps per side; borrow costs deducted from short P&L

| Metric | Discount Strategy | EW CEF Benchmark | SPY |
|---|---|---|---|
| CAGR | 1.5% | 1.3% | 12.0% |
| Sharpe | 0.34 | 0.17 | 0.72 |
| Max Drawdown | -11.3% | -43.9% | -35.7% |
| Calmar | 0.13 | 0.03 | 0.34 |

The strategy is market-neutral by design — its edge is discount reversion, not market beta.
The low drawdown (−11%) vs. the EW benchmark (−44%) reflects the effectiveness of the ETF hedge.
