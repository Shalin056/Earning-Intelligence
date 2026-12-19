"""
Step 1b: daily stock prices for every ticker, plus the S&P 500 index, from Yahoo Finance.

Output (data/raw/market/):
    stock_prices.csv     Date, Open, High, Low, Close, Volume, Dividends, Stock Splits, Ticker
    sp500_index.csv      the same columns for the index (Ticker = "SP500")
    collection_log.csv   which tickers succeeded and which failed
"""

from __future__ import annotations

import logging
import time

import pandas as pd
import yfinance as yf
from tqdm import tqdm

from config import END_DATE, RAW_DATA_DIR, START_DATE

log = logging.getLogger(__name__)

PAUSE_SECONDS = 0.1   # between requests, to be polite to Yahoo Finance
INDEX_SYMBOL = "^GSPC"


def download_prices(symbol: str, start: str, end: str) -> pd.DataFrame | None:
    """Daily prices for one symbol, or None if Yahoo has nothing for it."""
    prices = yf.Ticker(symbol).history(start=start, end=end)
    if prices.empty:
        return None
    prices["Ticker"] = symbol
    return prices.reset_index()


def collect_prices(tickers: list[str], start: str = START_DATE,
                   end: str = END_DATE) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Prices for every ticker. Returns (all prices, tickers that worked, tickers that failed)."""
    frames, succeeded, failed = [], [], []
    for ticker in tqdm(tickers, desc="Stock prices"):
        try:
            prices = download_prices(ticker, start, end)
        except Exception as error:  # noqa: BLE001  (yfinance raises many types; one bad ticker must not stop the run)
            log.warning("%s: %s", ticker, error)
            prices = None
        if prices is None:
            failed.append(ticker)
        else:
            frames.append(prices)
            succeeded.append(ticker)
        time.sleep(PAUSE_SECONDS)

    if not frames:
        raise RuntimeError("No prices were downloaded for any ticker.")
    log.info("Prices: %d of %d tickers succeeded", len(succeeded), len(tickers))
    if failed:
        log.warning("No prices for: %s", ", ".join(failed))
    return pd.concat(frames, ignore_index=True), succeeded, failed


def save_collection_log(output_dir, succeeded: list[str], failed: list[str]) -> None:
    """Two columns of different lengths: the tickers that worked and the ones that didn't."""
    table = pd.DataFrame({"Successful_Tickers": pd.Series(succeeded, dtype=object),
                          "Failed_Tickers": pd.Series(failed, dtype=object)})
    table.to_csv(output_dir / "collection_log.csv", index=False)


def run(tickers: list[str]) -> pd.DataFrame:
    prices, succeeded, failed = collect_prices(tickers)
    index = download_prices(INDEX_SYMBOL, START_DATE, END_DATE)
    if index is None:
        raise RuntimeError("Could not download the S&P 500 index.")
    index["Ticker"] = "SP500"

    output_dir = RAW_DATA_DIR / "market"
    output_dir.mkdir(parents=True, exist_ok=True)
    prices.to_csv(output_dir / "stock_prices.csv", index=False)
    index.to_csv(output_dir / "sp500_index.csv", index=False)
    save_collection_log(output_dir, succeeded, failed)
    log.info("Saved %s price rows to %s", f"{len(prices):,}", output_dir)
    return prices
