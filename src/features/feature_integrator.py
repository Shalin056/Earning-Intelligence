"""
Step 3c: join everything into one table, one row per call.

aligned data (call info, financials, prices)
  + FinBERT tone and embeddings
  + dictionary tone and text statistics
joined on (ticker, quarter). The target is added by the next step (target_enhancer).

Output: data/final/final_dataset.csv
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from config import FEATURES_DIR, FINAL_DATA_DIR, PROCESSED_DATA_DIR

log = logging.getLogger(__name__)

KEYS = ["ticker", "quarter"]


def numeric_with_keys(df: pd.DataFrame) -> pd.DataFrame:
    """The join keys plus every numeric column (drops text columns such as the call date)."""
    numeric = [c for c in df.select_dtypes("number").columns if c not in KEYS]
    return df[KEYS + numeric]


def run() -> pd.DataFrame:
    aligned = pd.read_csv(PROCESSED_DATA_DIR / "aligned" / "aligned_data.csv")
    finbert = pd.read_csv(FEATURES_DIR / "finbert_features.csv")
    nlp = pd.read_csv(FEATURES_DIR / "nlp_features.csv")

    dataset = (aligned
               .merge(numeric_with_keys(finbert), on=KEYS, how="left", validate="many_to_one")
               .merge(numeric_with_keys(nlp), on=KEYS, how="left", validate="many_to_one"))
    missing_text = int(dataset["mgmt_sentiment_score"].isna().sum())
    if missing_text:
        log.warning("%d calls have no FinBERT features", missing_text)

    FINAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(FINAL_DATA_DIR / "final_dataset.csv", index=False)
    stats = {"aligned_records": len(aligned), "finbert_records": len(finbert),
             "nlp_records": len(nlp), "final_records": len(dataset),
             "total_features": len(dataset.columns)}
    with open(FINAL_DATA_DIR / "integration_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    log.info("Final dataset: %s calls x %d columns", f"{len(dataset):,}", len(dataset.columns))
    return dataset
