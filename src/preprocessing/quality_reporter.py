"""
Step 2e: a short data-quality report on the aligned dataset.

Records coverage (calls, companies, dates), missing values, the look-ahead
check, the return distribution and each preprocessing step's counts, and draws
two charts: the return distribution and the number of calls per month.

Output: results/quality_reports/data_quality_report.json and results/figures/*.png
"""

from __future__ import annotations

import json
import logging
from datetime import datetime

import pandas as pd

from config import PROCESSED_DATA_DIR, RESULTS_DIR

log = logging.getLogger(__name__)

STEP_STATISTICS = {
    "cleaning": PROCESSED_DATA_DIR / "transcripts" / "cleaning_statistics.json",
    "segmentation": PROCESSED_DATA_DIR / "transcripts" / "segmentation_statistics.json",
    "normalization": PROCESSED_DATA_DIR / "financial" / "normalization_statistics.json",
    "alignment": PROCESSED_DATA_DIR / "aligned" / "alignment_statistics.json",
}


def build_report(aligned: pd.DataFrame) -> dict:
    """Coverage, missing values, look-ahead check and return distribution."""
    missing = aligned.isna().sum()
    returns = aligned["stock_return_3day"]
    lookahead = (pd.to_datetime(aligned["financial_date"])
                 > pd.to_datetime(aligned["transcript_date"])).sum()
    return {
        "calls": len(aligned),
        "columns": len(aligned.columns),
        "companies": int(aligned["ticker"].nunique()),
        "date_range": [aligned["transcript_date"].min(), aligned["transcript_date"].max()],
        "overall_completeness_pct": round(float(aligned.notna().mean().mean() * 100), 2),
        "columns_with_missing_values": {col: int(n) for col, n in missing[missing > 0].items()},
        "lookahead_violations": int(lookahead),
        "financial_gap_days": {"mean": float(aligned["financial_date_diff_days"].mean()),
                               "max": int(aligned["financial_date_diff_days"].max())},
        "return_3day": {"mean": float(returns.mean()), "std": float(returns.std()),
                        "positive_pct": float((returns > 0).mean() * 100)},
        "steps": {step: json.loads(path.read_text()) for step, path in STEP_STATISTICS.items()
                  if path.exists()},
        "created": datetime.now().isoformat(),
    }


def draw_charts(aligned: pd.DataFrame, folder) -> None:
    import matplotlib
    matplotlib.use("Agg")            # draw to files; no window needed
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(aligned["stock_return_3day"], bins=60, color="#4C72B0")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(xlabel="3-day stock return", ylabel="Calls", title="Return after the call")
    fig.tight_layout()
    fig.savefig(folder / "returns_distribution.png", dpi=120)
    plt.close(fig)

    months = pd.to_datetime(aligned["transcript_date"]).dt.to_period("M")
    per_month = months.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    per_month.plot(kind="bar", ax=ax, color="#4C72B0")
    ax.set(xlabel="Month", ylabel="Calls", title="Earnings calls per month")
    fig.tight_layout()
    fig.savefig(folder / "temporal_coverage.png", dpi=120)
    plt.close(fig)


def run() -> dict:
    aligned = pd.read_csv(PROCESSED_DATA_DIR / "aligned" / "aligned_data.csv")
    report = build_report(aligned)
    output_dir = RESULTS_DIR / "quality_reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "data_quality_report.json", "w") as f:
        json.dump(report, f, indent=2)
    draw_charts(aligned, RESULTS_DIR / "figures")
    log.info("Quality report: %s calls, %d companies, %.1f%% complete, %d look-ahead violations",
             f"{report['calls']:,}", report["companies"], report["overall_completeness_pct"],
             report["lookahead_violations"])
    return report
