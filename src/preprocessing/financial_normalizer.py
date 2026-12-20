"""
Step 2c: prepare the financial statement data.

Combines the two sources: SEC EDGAR first (true quarterly figures, as first
reported), and Yahoo Finance only for quarters EDGAR doesn't have. Then adds
six standard ratios (from the raw dollar values, so 0.25 still means 25%) and
carries each company's last known value forward over gaps. It deliberately
does NOT clip, median-fill or scale: those steps learn from the data, so they
run inside the model pipeline on each training fold (src/models/pipeline.py),
which keeps later quarters from shaping earlier features.

Input:  data/raw/financial/sec_financial_features.csv (if downloaded) and financial_features.csv
Output: data/processed/financial/financial_features_normalized.csv (+ metadata and statistics)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR

log = logging.getLogger(__name__)

# ratio name -> (numerator, denominator)
RATIOS = {
    "Profit_Margin": ("Net_Income", "Total_Revenue"),
    "Current_Ratio": ("Current_Assets", "Current_Liabilities"),
    "Debt_to_Equity": ("Total_Debt", "Total_Equity"),
    "Asset_Turnover": ("Total_Revenue", "Total_Assets"),
    "ROA": ("Net_Income", "Total_Assets"),
    "ROE": ("Net_Income", "Total_Equity"),
}


SAME_QUARTER_DAYS = 15   # two sources' dates this close apart describe the same quarter


def combine_sources(sec: pd.DataFrame, yahoo: pd.DataFrame) -> pd.DataFrame:
    """EDGAR rows, plus the Yahoo rows for quarters EDGAR doesn't cover."""
    if sec.empty:
        return yahoo
    sec_dates = sec[["Ticker", "Date"]].assign(sec_date=pd.to_datetime(sec["Date"]))
    yahoo = yahoo.assign(when=pd.to_datetime(yahoo["Date"].str[:10]))
    nearest = pd.merge_asof(
        yahoo.sort_values("when"), sec_dates.drop(columns="Date").sort_values("sec_date"),
        left_on="when", right_on="sec_date", by="Ticker", direction="nearest",
        tolerance=pd.Timedelta(days=SAME_QUARTER_DAYS))
    extra = nearest[nearest["sec_date"].isna()].drop(columns=["when", "sec_date"])
    combined = pd.concat([sec, extra.assign(Date=extra["Date"].str[:10])], ignore_index=True)
    return combined.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def add_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Add each ratio whose inputs exist. A zero denominator gives 0; a missing input gives NaN."""
    df = df.copy()
    for name, (top, bottom) in RATIOS.items():
        if top in df.columns and bottom in df.columns:
            df[name] = np.where(df[bottom] != 0, df[top] / df[bottom], 0)
    return df


def fill_forward(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Carry each company's last known value forward (earlier filings only, never later ones)."""
    df = df.sort_values(["Ticker", "Date"]).copy()
    df[columns] = df.groupby("Ticker")[columns].ffill()
    df[columns] = df[columns].replace([np.inf, -np.inf], np.nan)
    return df


def run() -> pd.DataFrame:
    folder = RAW_DATA_DIR / "financial"
    yahoo = pd.read_csv(folder / "financial_features.csv")
    sec_path = folder / "sec_financial_features.csv"
    sec = pd.read_csv(sec_path) if sec_path.exists() else pd.DataFrame()
    raw = combine_sources(sec, yahoo)
    log.info("Financial statements: %s from SEC EDGAR, %s from Yahoo Finance",
             f"{len(sec):,}", f"{len(raw) - len(sec):,}")
    with_ratios = add_ratios(raw)
    features = [c for c in with_ratios.columns if c not in ("Ticker", "Date")]
    rows_with_gaps = int(with_ratios[features].isna().any(axis=1).sum())
    prepared = fill_forward(with_ratios, features)

    output_dir = PROCESSED_DATA_DIR / "financial"
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(output_dir / "financial_features_normalized.csv", index=False)
    metadata = {
        "features": features,
        "ratios": [name for name in RATIOS if name in prepared.columns],
        "note": "clipping, filling and scaling are fitted per training fold "
                "in src/models/pipeline.py",
        "created": datetime.now().isoformat(),
    }
    with open(output_dir / "normalization_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    stats = {
        "total_records": len(raw),
        "successfully_normalized": len(prepared),
        "records_with_missing_values": rows_with_gaps,
        "features_normalized": len(features),
    }
    with open(output_dir / "normalization_statistics.json", "w") as f:
        json.dump(stats, f, indent=2)
    log.info("Prepared %s statements with %d features (%d ratios); %s rows had gaps before filling",
             f"{len(prepared):,}", len(features), len(metadata["ratios"]), f"{rows_with_gaps:,}")
    return prepared
