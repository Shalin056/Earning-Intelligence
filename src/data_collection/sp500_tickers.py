"""
Step 1a: the list of current S&P 500 companies, read from Wikipedia.

Output (data/raw/market/):
    sp500_tickers.csv       one row per company: ticker, name, sector, ...
    sp500_ticker_list.txt   just the tickers, one per line
"""

from __future__ import annotations

import logging
from datetime import datetime
from io import StringIO

import pandas as pd
import requests

from config import RAW_DATA_DIR

log = logging.getLogger(__name__)

WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
# Wikipedia refuses requests that don't look like they come from a browser.
BROWSER_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

# Wikipedia column -> our column name
COLUMNS = {
    "Symbol": "Ticker",
    "Security": "Company_Name",
    "GICS Sector": "Sector",
    "GICS Sub-Industry": "Sub_Industry",
    "Headquarters Location": "Headquarters",
    "Date added": "Date_Added",
    "Founded": "Founded",
}


def collect_tickers() -> pd.DataFrame:
    """Download the constituents table. Raises if Wikipedia can't be reached."""
    response = requests.get(WIKIPEDIA_URL, headers=BROWSER_HEADERS, timeout=30)
    response.raise_for_status()
    table = pd.read_html(StringIO(response.text))[0]   # the first table lists current members

    tickers = table[list(COLUMNS)].rename(columns=COLUMNS)
    # Yahoo spells share classes with a dash: BRK.B -> BRK-B
    tickers["Ticker"] = tickers["Ticker"].str.replace(".", "-")
    tickers["Collection_Date"] = datetime.now().strftime("%Y-%m-%d")
    log.info("Collected %d companies in %d sectors", len(tickers), tickers["Sector"].nunique())
    return tickers


def save_tickers(tickers: pd.DataFrame) -> None:
    output_dir = RAW_DATA_DIR / "market"
    output_dir.mkdir(parents=True, exist_ok=True)
    tickers.to_csv(output_dir / "sp500_tickers.csv", index=False)
    tickers["Ticker"].to_csv(output_dir / "sp500_ticker_list.txt", index=False, header=False)
    log.info("Saved tickers to %s", output_dir)


def run() -> pd.DataFrame:
    tickers = collect_tickers()
    save_tickers(tickers)
    return tickers
