"""
CEF Case Study — Feature Engineering
Fetches external market data via yfinance and builds factor time series.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).parent.parent
CACHE_PATH = DATA_DIR / "output" / "market_factors.pkl"

MARKET_TICKERS = {
    "SPY": "SPY",
    "AGG": "AGG",
    "MUB": "MUB",
    "HYG": "HYG",
    "LQD": "LQD",
    "TLT": "TLT",
    "VIX": "^VIX",
    "IEF": "IEF",
}

HEDGE_ETF_MAP = {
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


def fetch_market_data(start: str = "2015-01-01", end: str = "2024-07-01",
                      use_cache: bool = True) -> pd.DataFrame:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if use_cache and CACHE_PATH.exists():
        return pd.read_pickle(CACHE_PATH)

    frames = {}
    for label, sym in MARKET_TICKERS.items():
        try:
            raw = yf.download(sym, start=start, end=end, auto_adjust=True, progress=False)
            frames[label] = raw["Close"].squeeze()
        except Exception as e:
            print(f"  Warning: could not fetch {sym}: {e}")

    mkt = pd.DataFrame(frames)
    mkt.index = pd.to_datetime(mkt.index)
    mkt.index.name = "date"

    # Forward-fill VIX weekends; drop rows where all are NaN
    mkt = mkt.ffill().dropna(how="all")
    mkt.to_pickle(CACHE_PATH)
    return mkt


def build_factor_returns(mkt: pd.DataFrame) -> pd.DataFrame:
    """Daily and weekly log returns + VIX level for regression."""
    factors = pd.DataFrame(index=mkt.index)
    for col in ["SPY", "AGG", "MUB", "HYG", "TLT", "IEF"]:
        if col in mkt.columns:
            factors[f"{col}_ret"] = np.log(mkt[col] / mkt[col].shift(1))
    if "VIX" in mkt.columns:
        factors["VIX"] = mkt["VIX"]
        factors["VIX_chg"] = mkt["VIX"].diff()
    # Credit spread proxy: HYG - LQD return differential
    if "HYG" in mkt.columns and "LQD" in mkt.columns:
        factors["credit_spread_chg"] = (
            np.log(mkt["HYG"] / mkt["HYG"].shift(1)) -
            np.log(mkt["LQD"] / mkt["LQD"].shift(1))
        )
    return factors.dropna(how="all")


if __name__ == "__main__":
    mkt = fetch_market_data(use_cache=False)
    print(mkt.tail())
    fac = build_factor_returns(mkt)
    print(fac.describe())
