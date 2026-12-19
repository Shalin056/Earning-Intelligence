"""
Step 2d: line each call up with what was known before it and what happened after.

For every call:
  * financials: the latest statement dated ON OR BEFORE the call. Prefer one
    within 120 days; otherwise accept up to 180 days old (marked "fallback",
    mostly 2022-2023 calls, because Yahoo's history is short). Older: dropped.
  * prices: the last close on or before the call date, and the close 3 trading
    days after it (the target's return window).
Then it checks that no record uses information from after the call.

Input:  segmented transcripts, financial_features_normalized.csv, stock_prices.csv
Output: data/processed/aligned/aligned_data.csv (+ statistics and metadata JSON)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime

import pandas as pd
from tqdm import tqdm

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR

log = logging.getLogger(__name__)

TIGHT_WINDOW_DAYS = 120      # a normal quarterly reporting cadence
FALLBACK_MAX_DAYS = 180      # older financials are too stale to use
DAYS_AFTER = 3               # trading days in the return window


def to_naive_dates(dates: pd.Series) -> pd.Series:
    """Parse dates with or without time zones into plain (UTC-based) dates."""
    return pd.to_datetime(dates, utc=True).dt.tz_convert(None)


def load_inputs():
    with open(PROCESSED_DATA_DIR / "transcripts" / "transcripts_segmented.json",
              encoding="utf-8") as f:
        transcripts = json.load(f)
    financials = pd.read_csv(PROCESSED_DATA_DIR / "financial" / "financial_features_normalized.csv")
    financials["Date"] = to_naive_dates(financials["Date"])
    prices = pd.read_csv(RAW_DATA_DIR / "market" / "stock_prices.csv")
    prices["Date"] = to_naive_dates(prices["Date"])
    return transcripts, financials, prices


def call_date(transcript: dict) -> pd.Timestamp:
    """The call's date, or the end of its fiscal quarter if the date is missing."""
    if transcript.get("date"):
        return pd.to_datetime(transcript["date"]).tz_localize(None)
    quarter, year = transcript["quarter"].split()            # e.g. "Q2 2023"
    quarter_end = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}[int(quarter[1])]
    return pd.to_datetime(f"{year}-{quarter_end}")


def match_financials(ticker_financials: pd.DataFrame | None, date: pd.Timestamp):
    """(best statement row, match type). Match type: tight | fallback | too_stale | no_data."""
    if ticker_financials is None:
        return None, "no_data"
    days_before = (date - ticker_financials["Date"]).dt.days
    past = days_before[days_before >= 0]            # never a statement dated after the call
    for match_type, limit in (("tight", TIGHT_WINDOW_DAYS), ("fallback", FALLBACK_MAX_DAYS)):
        candidates = past[past <= limit]
        if not candidates.empty:
            return ticker_financials.loc[candidates.idxmin()], match_type
    return None, ("too_stale" if not past.empty else "no_data")


def price_window(ticker_prices: pd.DataFrame | None, date: pd.Timestamp) -> dict | None:
    """Close on or before the call, and the close DAYS_AFTER trading days later."""
    if ticker_prices is None:
        return None
    before = ticker_prices[ticker_prices["Date"] <= date]
    after = ticker_prices[ticker_prices["Date"] > date]
    if before.empty or after.empty:
        return None
    first, last = before.iloc[-1], after.iloc[min(DAYS_AFTER - 1, len(after) - 1)]
    return {"price_before": float(first["Close"]), "date_before": first["Date"],
            "price_after": float(last["Close"]), "date_after": last["Date"],
            "return_3day": (last["Close"] - first["Close"]) / first["Close"]}


def align_transcript(transcript: dict, statement: pd.Series, match_type: str,
                     window: dict, date: pd.Timestamp) -> dict:
    """One aligned record: call info, timing, speaker word counts, prices and financials."""
    record = {
        "ticker": transcript["ticker"],
        "company_name": transcript.get("company_name", ""),
        "quarter": transcript["quarter"],
        "transcript_date": date.strftime("%Y-%m-%d"),
        "fiscal_year": transcript.get("fiscal_year", 0),
        "fiscal_quarter": transcript.get("fiscal_quarter", 0),
        "financial_date": statement["Date"].strftime("%Y-%m-%d"),
        "financial_date_diff_days": int((date - statement["Date"]).days),
        "financial_match_type": match_type,
        "market_date_before": window["date_before"].strftime("%Y-%m-%d"),
        "market_date_after": window["date_after"].strftime("%Y-%m-%d"),
        "total_management_words": transcript.get("management_word_count", 0),
        "total_analyst_words": transcript.get("analyst_word_count", 0),
        "management_analyst_ratio": transcript.get("management_analyst_ratio", 0),
        "price_before_earnings": window["price_before"],
        "price_after_earnings": window["price_after"],
        "stock_return_3day": window["return_3day"],
        "is_temporally_valid": True,
        "alignment_timestamp": datetime.now().isoformat(),
    }
    for item, value in statement.drop(["Ticker", "Date"]).items():
        record[f"financial_{item}"] = value
    return record


def lookahead_problems(aligned: pd.DataFrame) -> list[str]:
    """Every way a record could use information from after the call (should be none)."""
    dates = {c: pd.to_datetime(aligned[c]) for c in
             ("transcript_date", "financial_date", "market_date_before", "market_date_after")}
    call = dates["transcript_date"]
    checks = {
        "financial statement dated after the call": dates["financial_date"] > call,
        "'before' price dated after the call": dates["market_date_before"] > call,
        "'after' price not after the call": dates["market_date_after"] <= call,
    }
    return [f"{int(bad.sum())} records: {name}" for name, bad in checks.items() if bad.any()]


def run() -> pd.DataFrame:
    transcripts, financials, prices = load_inputs()
    financials_by_ticker = dict(tuple(financials.groupby("Ticker")))
    prices_by_ticker = {ticker: rows.sort_values("Date")
                        for ticker, rows in prices.groupby("Ticker")}

    counts = dict.fromkeys(["tight", "fallback", "too_stale", "no_data", "no_prices"], 0)
    records = []
    for transcript in tqdm(transcripts, desc="Aligning"):
        ticker, date = transcript["ticker"], call_date(transcript)
        statement, match_type = match_financials(financials_by_ticker.get(ticker), date)
        if statement is None:
            counts[match_type] += 1
            continue
        window = price_window(prices_by_ticker.get(ticker), date)
        if window is None:
            counts["no_prices"] += 1
            continue
        counts[match_type] += 1
        records.append(align_transcript(transcript, statement, match_type, window, date))

    aligned = pd.DataFrame(records)
    problems = lookahead_problems(aligned)
    if problems:
        raise RuntimeError("Look-ahead found in the aligned data: " + "; ".join(problems))

    output_dir = PROCESSED_DATA_DIR / "aligned"
    output_dir.mkdir(parents=True, exist_ok=True)
    aligned.to_csv(output_dir / "aligned_data.csv", index=False)
    stats = {
        "total_transcripts": len(transcripts),
        "successfully_aligned": len(aligned),
        "aligned_tight_window": counts["tight"],
        "aligned_fallback": counts["fallback"],
        "missing_financial_data": counts["no_data"],
        "too_stale": counts["too_stale"],
        "missing_market_data": counts["no_prices"],
        "final_aligned_records": len(aligned),
    }
    with open(output_dir / "alignment_statistics.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    metadata = {
        "total_records": len(aligned), "total_features": len(aligned.columns),
        "date_range": {"earliest": aligned["transcript_date"].min(),
                       "latest": aligned["transcript_date"].max()},
        "temporal_validation": "PASSED",
        "alignment_timestamp": datetime.now().isoformat(),
    }
    with open(output_dir / "alignment_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    log.info("Aligned %s of %s calls (%d with stale financials); no look-ahead found",
             f"{len(aligned):,}", f"{len(transcripts):,}", counts["fallback"])
    return aligned
