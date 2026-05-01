"""
CEF Case Study — Data Loading & Core Preprocessing
Loads pkl files, computes discounts, tags sponsors/categories, aggregates borrow.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent.parent

SPONSOR_PATTERNS = [
    ("BlackRock", r"\bblackrock\b"),
    ("Nuveen", r"\bnuveen\b"),
    ("PIMCO", r"\bpimco\b"),
    ("Eaton Vance", r"\beaton\s+vance\b"),
    ("Cohen & Steers", r"\bcohen\s*[&and]+\s*steers\b"),
    ("Gabelli", r"\bgabelli\b"),
    ("Calamos", r"\bcalamos\b"),
    ("First Trust", r"\bfirst\s+trust\b"),
    ("Aberdeen", r"\baberdeen\b"),
    ("Western Asset", r"\bwestern\s+asset\b"),
    ("Templeton", r"\btempleton\b"),
    ("Royce", r"\broyce\b"),
    ("Tortoise", r"\btortoise\b"),
    ("Kayne Anderson", r"\bkayne\s+anderson\b"),
    ("MFS", r"\bmfs\b"),
    ("Invesco", r"\binvesco\b"),
    ("Voya", r"\bvoya\b"),
    ("Virtus", r"\bvirtus\b"),
    ("Legg Mason", r"\blegg\s+mason\b"),
    ("Franklin", r"\bfranklin\b"),
    ("Neuberger Berman", r"\bneuberger\s+berman\b"),
    ("DoubleLine", r"\bdoubleline\b"),
    ("AllianceBernstein", r"\balliance\s*bernstein\b"),
    ("Putnam", r"\bputnam\b"),
    ("Pioneer", r"\bpioneer\b"),
    ("Adams", r"\badams\b"),
    ("DNP", r"\bdnp\b"),
    ("Advent", r"\badvent\b"),
    ("ClearBridge", r"\bclearbridge\b"),
    ("Guggenheim", r"\bguggenheim\b"),
    ("Lazard", r"\blazard\b"),
    ("Eagle Point", r"\beagle\s+point\b"),
    ("Oxford Lane", r"\boxford\s+lane\b"),
    ("Ares", r"\bares\b"),
    ("Blue Owl", r"\bblue\s+owl\b"),
    ("Prospect Capital", r"\bprospect\s+capital\b"),
    ("Saratoga", r"\bsaratoga\b"),
    ("Tekla", r"\btekla\b"),
    ("Special Opportunities", r"\bspecial\s+opportunities\b"),
]

CATEGORY_PATTERNS = [
    ("Municipal", r"\b(municipal|muni)\b"),
    ("High Yield", r"\b(high\s+yield|high-yield|junk)\b"),
    ("Senior Loan / Floating Rate", r"\b(senior\s+loan|floating\s+rate|bank\s+loan)\b"),
    ("Investment Grade", r"\b(investment\s+grade|corp\w*\s+bond)\b"),
    ("MLP / Energy / Infrastructure", r"\b(mlp|energy|infrastructure|pipeline|master\s+limited)\b"),
    ("Real Estate", r"\b(real\s+estate|reit)\b"),
    ("Emerging Markets", r"\b(emerging\s+market|em\s+)\b"),
    ("Global / International", r"\b(global|international|world|foreign)\b"),
    ("Equity", r"\b(equity|stock|common\s+stock|dividend|growth)\b"),
    ("Multi-Asset / Income", r"\b(multi.?asset|income|total\s+return|balanced)\b"),
]


def _extract_sponsor(name: str) -> str:
    name_lower = name.lower()
    for sponsor, pattern in SPONSOR_PATTERNS:
        if re.search(pattern, name_lower):
            return sponsor
    return "Other"


def _extract_category(name: str) -> str:
    name_lower = name.lower()
    for category, pattern in CATEGORY_PATTERNS:
        if re.search(pattern, name_lower):
            return category
    return "Other / Fixed Income"


def load_meta() -> pd.DataFrame:
    meta = pd.read_pickle(DATA_DIR / "meta.pkl")
    meta["sponsor"] = meta["name"].fillna("").apply(_extract_sponsor)
    meta["fund_category"] = meta["name"].fillna("").apply(_extract_category)
    meta["is_delisted"] = meta["isdelisted"].str.upper() == "Y"
    return meta[["ticker", "name", "exchange", "is_delisted", "sponsor", "fund_category",
                 "firstpricedate", "lastpricedate"]].copy()


def load_prices() -> pd.DataFrame:
    prices = pd.read_pickle(DATA_DIR / "prices.pkl")
    prices["date"] = pd.to_datetime(prices["date"])
    return prices[["ticker", "date", "close", "closeadj", "closeunadj", "volume"]].copy()


def load_navs() -> pd.DataFrame:
    navs = pd.read_pickle(DATA_DIR / "navs.pkl")
    navs["date"] = pd.to_datetime(navs["date"])
    # Drop duplicate (date, ticker) keeping last
    navs = navs.drop_duplicates(subset=["date", "ticker"], keep="last")
    return navs


def load_borrow_daily() -> pd.DataFrame:
    """Aggregate intraday borrow snapshots to daily: last snapshot per (ticker, date)."""
    borrow = pd.read_pickle(DATA_DIR / "borrow.pkl")
    borrow = borrow.rename(columns={"#SYM": "ticker"})
    borrow["date"] = borrow["datetime"].dt.normalize()
    # Last snapshot per (ticker, date)
    borrow_daily = (
        borrow.sort_values("datetime")
        .groupby(["ticker", "date"], as_index=False)
        .last()[["ticker", "date", "FEERATE", "AVAILABLE"]]
        .rename(columns={"FEERATE": "fee_rate", "AVAILABLE": "available_shares"})
    )
    return borrow_daily


def build_discount_panel(min_obs: int = 60) -> pd.DataFrame:
    """
    Build the master daily panel:
      ticker | date | close | closeadj | volume | nav | discount
      | sponsor | fund_category | is_delisted | fee_rate | available_shares
    """
    prices = load_prices()
    navs = load_navs()
    meta = load_meta()
    borrow = load_borrow_daily()

    # Inner join prices + navs on (ticker, date)
    panel = prices.merge(navs, on=["ticker", "date"], how="inner")
    panel = panel[panel["nav"] > 0].copy()

    # Discount = (price - nav) / nav
    panel["discount"] = (panel["close"] - panel["nav"]) / panel["nav"]

    # Attach metadata
    panel = panel.merge(meta[["ticker", "sponsor", "fund_category", "is_delisted"]],
                        on="ticker", how="left")

    # Attach borrow (left join — not all funds have borrow data)
    panel = panel.merge(borrow, on=["ticker", "date"], how="left")

    # Drop funds with too few observations
    obs_counts = panel.groupby("ticker")["date"].count()
    valid_tickers = obs_counts[obs_counts >= min_obs].index
    panel = panel[panel["ticker"].isin(valid_tickers)].copy()

    # Deduplicate (ticker, date) — keep last
    panel = panel.drop_duplicates(subset=["ticker", "date"], keep="last")
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    return panel


if __name__ == "__main__":
    panel = build_discount_panel()
    print(f"Panel shape: {panel.shape}")
    print(f"Date range: {panel['date'].min()} → {panel['date'].max()}")
    print(f"Unique tickers: {panel['ticker'].nunique()}")
    print(f"Sponsors: {panel['sponsor'].value_counts().head(10)}")
    print(f"Categories: {panel['fund_category'].value_counts()}")
    print(panel.head())
