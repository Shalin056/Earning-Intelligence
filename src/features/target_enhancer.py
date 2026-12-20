"""
Step 4: add what the model predicts.

abnormal_return = the stock's 3-day return - the S&P 500's return over the same days
label_binary    = 1 if abnormal_return > 0 (the stock beat the market), else 0

The S&P 500 window uses the same two dates as the stock's return: the last
close on or before the call, and the close three trading days after it.

Updates data/final/final_dataset.csv in place.
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from config import FINAL_DATA_DIR, RAW_DATA_DIR

log = logging.getLogger(__name__)


def index_return(dataset: pd.DataFrame, index: pd.DataFrame) -> pd.Series:
    """S&P 500 return from the last close on/before the 'before' date
    to the first close on/after the 'after' date."""
    index = index.sort_values("Date")[["Date", "Close"]]
    windows = pd.DataFrame({
        "row": range(len(dataset)),
        "before": pd.to_datetime(dataset["market_date_before"]).to_numpy(),
        "after": pd.to_datetime(dataset["market_date_after"]).to_numpy(),
    })
    start = pd.merge_asof(windows.sort_values("before"), index, left_on="before",
                          right_on="Date", direction="backward")
    end = pd.merge_asof(windows.sort_values("after"), index, left_on="after",
                        right_on="Date", direction="forward")
    start_close = start.set_index("row")["Close"].sort_index()
    end_close = end.set_index("row")["Close"].sort_index()
    return pd.Series(((end_close - start_close) / start_close).to_numpy(), index=dataset.index)


def add_target(dataset: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    dataset = dataset.copy()
    dataset["sp500_return_3day"] = index_return(dataset, index)
    # No index price for the window: fall back to the raw return (does not happen in practice).
    index_part = dataset["sp500_return_3day"].fillna(0)
    dataset["abnormal_return"] = dataset["stock_return_3day"] - index_part
    dataset["label_binary"] = (dataset["abnormal_return"] > 0).astype(int)
    return dataset


def run() -> pd.DataFrame:
    index = pd.read_csv(RAW_DATA_DIR / "market" / "sp500_index.csv")
    index["Date"] = pd.to_datetime(index["Date"], utc=True).dt.tz_convert(None)
    path = FINAL_DATA_DIR / "final_dataset.csv"
    dataset = add_target(pd.read_csv(path), index)
    dataset.to_csv(path, index=False)

    stats = {
        "total_records": len(dataset),
        "abnormal_returns_calculated": int(dataset["sp500_return_3day"].notna().sum()),
        "positive_labels": int(dataset["label_binary"].sum()),
        "negative_labels": int((dataset["label_binary"] == 0).sum()),
    }
    with open(FINAL_DATA_DIR / "target_enhancement_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    log.info("Target added: %s of %s calls beat the S&P 500 (%.1f%%)",
             f"{stats['positive_labels']:,}", f"{len(dataset):,}",
             100 * stats["positive_labels"] / len(dataset))
    return dataset
