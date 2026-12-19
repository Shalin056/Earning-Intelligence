import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_toy_dataset(n: int = 300, seed: int = 0, signal: float = 1.0) -> pd.DataFrame:
    """Small synthetic stand-in for final_dataset.csv with a learnable text signal."""
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime("2022-01-03") + pd.to_timedelta(np.sort(rng.integers(0, 900, n)), unit="D")
    tone = rng.normal(size=n)
    df = pd.DataFrame({
        "ticker": rng.choice(["AAA", "BBB", "CCC", "DDD"], n),
        "company_name": "Toy Co",
        "quarter": "Q1 2023",
        "transcript_date": dates,
        "market_date_before": dates - pd.Timedelta(days=1),
        "market_date_after": dates + pd.Timedelta(days=3),
        "price_before_earnings": rng.uniform(50, 150, n),
        "price_after_earnings": rng.uniform(50, 150, n),
        "financial_ROE": rng.normal(size=n),
        "financial_Total_Revenue": rng.lognormal(20, 1, n),
        "lm_net_sentiment": tone,
        "word_count": rng.integers(2000, 9000, n),
        "total_management_words": 0,  # constant column, like the real data
    })
    df.loc[rng.choice(n, 10, replace=False), "financial_ROE"] = np.nan
    emb = rng.normal(size=(n, 768)) * 0.1
    emb[:, 0] += tone
    df = pd.concat([df, pd.DataFrame(emb, columns=[f"embedding_{i:03d}" for i in range(768)])], axis=1)
    logit = signal * tone + rng.normal(scale=1.0, size=n)
    df["abnormal_return"] = logit / 50
    df["stock_return_3day"] = df["abnormal_return"] + 0.001
    df["label_binary"] = (df["abnormal_return"] > 0).astype(int)
    return df


@pytest.fixture
def toy_df():
    return make_toy_dataset()


SAMPLE_TRANSCRIPT = """Operator

Good afternoon and welcome to the Toy Corp first quarter earnings call.

Jane Doe - CEO

Thank you. Revenue grew strongly this quarter and margins improved. We remain confident
in our outlook, although supply chain headwinds and uncertainty in demand persist.

John Roe - CFO

Gross margin expanded to 45 percent. We reduced debt and increased our dividend.

Question-and-Answer Session

Operator

Our next question comes from Alex Smith with Morgan Stanley.

Alex Smith

Can you talk about the risk to margins if costs keep rising? What is the downside case?

Jane Doe

We see some risk, but our pricing actions should offset most of the pressure.
"""
