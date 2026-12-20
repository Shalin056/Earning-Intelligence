"""
Every pipeline stage in one table, so `python ecrie.py <stage>` can run any of them.

Each stage function does its work and raises if something goes wrong;
`run_stage` is the single place that catches the error, logs it and reports
failure. Imports sit inside each function so heavy libraries (torch,
yfinance, datasets) load only for the stage that needs them.
"""

from __future__ import annotations

import logging

from config import RAW_DATA_DIR

log = logging.getLogger(__name__)


# ── 1. Data collection ─────────────────────────────────────────────────
def collect_market() -> None:
    from src.data_collection import market_data, sp500_tickers

    tickers = sp500_tickers.run()
    market_data.run(tickers["Ticker"].tolist())


def collect_financials() -> None:
    import pandas as pd

    from src.data_collection import financial_statements

    tickers = pd.read_csv(RAW_DATA_DIR / "market" / "sp500_tickers.csv")["Ticker"].tolist()
    financial_statements.run(tickers)


def collect_sec_financials() -> None:
    import pandas as pd

    from src.data_collection import sec_financials

    tickers = pd.read_csv(RAW_DATA_DIR / "market" / "sp500_tickers.csv")["Ticker"].tolist()
    sec_financials.run(tickers)


def download_transcripts(limit: int | None = None) -> None:
    from src.data_collection import transcript_download

    transcript_download.download_transcripts(limit=limit)


# ── 2. Preprocessing ───────────────────────────────────────────────────
def clean_transcripts() -> None:
    from src.preprocessing import transcript_cleaner

    transcript_cleaner.run()


def segment_speakers() -> None:
    from src.preprocessing import speaker_segmenter

    speaker_segmenter.run()


def normalize_financials() -> None:
    from src.preprocessing import financial_normalizer

    financial_normalizer.run()


def align_temporal() -> None:
    from src.preprocessing import temporal_aligner

    temporal_aligner.run()


def quality_report() -> None:
    from src.preprocessing import quality_reporter

    quality_reporter.run()


# ── 3. Features + target ───────────────────────────────────────────────
def finbert_features() -> None:
    from src.features import finbert_extractor

    finbert_extractor.run()


def nlp_features() -> None:
    from src.features import nlp_features as nlp

    nlp.run()


def integrate_features() -> None:
    from src.features import feature_integrator

    feature_integrator.run()


def build_target() -> None:
    from src.features import target_enhancer

    target_enhancer.run()


# ── 4. Modelling ───────────────────────────────────────────────────────
def evaluate() -> None:
    from src.evaluation.walk_forward import run_evaluation

    run_evaluation()


def train() -> None:
    from src.models.train_final import train_final_model

    train_final_model()


def agent() -> None:
    from src.agentic.orchestrator import run_orchestrator

    if run_orchestrator()["status"] == "failed":
        raise RuntimeError("The agent run failed; see results/orchestration/latest_run.md")


# name -> (function, group, what it does). Listed in the order a full run needs.
STAGES = {
    "collect-market": (collect_market, "collect", "S&P 500 tickers + daily prices (yfinance)"),
    "collect-financials": (collect_financials, "collect", "Quarterly financials (Yahoo Finance)"),
    "collect-sec": (collect_sec_financials, "collect", "Quarterly financials (SEC EDGAR)"),
    "download-transcripts": (download_transcripts, "collect", "Real transcripts (Hugging Face)"),
    "clean": (clean_transcripts, "preprocess", "Strip boilerplate, tidy the text"),
    "segment": (segment_speakers, "preprocess", "Split management vs analyst speech"),
    "normalize": (normalize_financials, "preprocess", "Financial ratios + forward-fill gaps"),
    "align": (align_temporal, "preprocess", "Match calls to prior financials + prices"),
    "quality": (quality_report, "preprocess", "Data-quality report"),
    "finbert": (finbert_features, "features", "FinBERT tone + 768-number embeddings"),
    "nlp": (nlp_features, "features", "Dictionary tone + text statistics"),
    "integrate": (integrate_features, "features", "Join everything into one dataset"),
    "target": (build_target, "features", "3-day return vs the S&P 500 + label"),
    "evaluate": (evaluate, "model", "Walk-forward CV with CIs and DeLong tests"),
    "train": (train, "model", "Fit the selected model, save the bundle"),
    "agent": (agent, "model", "LangGraph run: quality gates -> select -> train"),
}

GROUPS = {
    "collect": ["collect-market", "collect-financials", "collect-sec", "download-transcripts"],
    "preprocess": ["clean", "segment", "normalize", "align", "quality"],
    "features": ["finbert", "nlp", "integrate", "target"],
    "model": ["evaluate", "train"],
}
# Everything needed to go from raw transcripts on disk to a fresh final dataset.
REBUILD_DATASET = GROUPS["preprocess"] + GROUPS["features"]


def run_stage(name: str, **kwargs) -> bool:
    """Run one stage. Returns False (after logging the full error) if it fails."""
    function = STAGES[name][0]
    log.info("── %s ──", name)
    try:
        function(**kwargs)
    except Exception:  # any failure stops the run; the traceback is logged
        log.exception("Stage '%s' failed", name)
        return False
    log.info("── %s: done ──", name)
    return True


def run_many(names: list[str]) -> bool:
    """Run stages in order, stopping at the first failure."""
    return all(run_stage(name) for name in names)
