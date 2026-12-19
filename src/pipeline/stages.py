"""
Every pipeline stage behind one registry, so `python ecrie.py <stage>` replaces
the 37 separate run_phase*/verify_* scripts the project used to have.

Imports are kept inside each function: heavy libraries (torch, yfinance,
datasets) are only loaded by the stage that needs them.
"""

from __future__ import annotations

from collections import OrderedDict

from config import RAW_DATA_DIR


def _ok(result) -> bool:
    # Legacy classes return True/False, a DataFrame, or a tuple; None/False = failure.
    return result is not None and result is not False


# ── 1. Data collection ─────────────────────────────────────────────────
def collect_market() -> bool:
    from src.data_collection.market_data import MarketDataCollector
    from src.data_collection.sp500_tickers import SP500TickerCollector

    tickers_df = SP500TickerCollector().run()
    if tickers_df is None:
        return False
    stock, _ = MarketDataCollector(tickers_df["Ticker"].tolist()).run()
    return stock is not None


def collect_financials() -> bool:
    import pandas as pd

    from src.data_collection.financial_statements import FinancialStatementsCollector

    tickers = pd.read_csv(RAW_DATA_DIR / "market" / "sp500_tickers.csv")["Ticker"].tolist()
    income, *_ = FinancialStatementsCollector(tickers).run()
    return income is not None


def download_transcripts(limit: int | None = None) -> bool:
    from src.data_collection.transcript_download import download_transcripts as dl

    return dl(limit=limit).exists()


# ── 2. Preprocessing ───────────────────────────────────────────────────
def clean_transcripts() -> bool:
    from src.preprocessing.transcript_cleaner import TranscriptCleaner

    return _ok(TranscriptCleaner().run(real_only=True))


def segment_speakers() -> bool:
    from src.preprocessing.speaker_segmenter import SpeakerSegmenter

    return _ok(SpeakerSegmenter().run())


def normalize_financials() -> bool:
    from src.preprocessing.financial_normalizer import FinancialNormalizer

    return _ok(FinancialNormalizer().run())


def align_temporal() -> bool:
    from src.preprocessing.temporal_aligner import TemporalAligner

    return _ok(TemporalAligner().run())


def quality_report() -> bool:
    from src.preprocessing.quality_reporter import DataQualityReporter

    return _ok(DataQualityReporter().run())


# ── 3. Features + target ───────────────────────────────────────────────
def finbert_features() -> bool:
    from src.features.finbert_extractor import FinBERTExtractor

    return _ok(FinBERTExtractor(batch_size=32).run())


def nlp_features() -> bool:
    from src.features.nlp_features import NLPFeatureExtractor

    return _ok(NLPFeatureExtractor().run())


def integrate_features() -> bool:
    from src.features.feature_integrator import FeatureIntegrator

    return _ok(FeatureIntegrator().run())


def build_target() -> bool:
    from src.features.target_enhancer import TargetEnhancer

    return _ok(TargetEnhancer().run())


# ── 4. Modelling (current) ─────────────────────────────────────────────
def evaluate() -> bool:
    from src.evaluation.walk_forward import run_evaluation

    return bool(run_evaluation())


def train() -> bool:
    from src.models.train_final import train_final_model

    return bool(train_final_model())


def agent() -> bool:
    from src.agentic.orchestrator import run_orchestrator

    return run_orchestrator()["status"] != "failed"


# ── 5. Original course-project experiments (kept for reference) ─────────
def legacy_baselines() -> bool:
    from src.models.baseline_models import BaselineModels

    BaselineModels().run()
    return True


def legacy_xgboost() -> bool:
    from src.models.xgboost_models import XGBoostModels

    return _ok(XGBoostModels().run())


def legacy_validation() -> bool:
    from src.models.model_validator import ModelValidator

    return _ok(ModelValidator().run())


def legacy_feature_agent() -> bool:
    from src.agentic.feature_engineer_agent import AgenticFeatureEngineer

    return _ok(AgenticFeatureEngineer().run())


def legacy_strategy_search() -> bool:
    from src.agentic.agentic_optimizer import AgenticAI

    return _ok(AgenticAI().run(max_iterations=8))


STAGES: "OrderedDict[str, tuple]" = OrderedDict([
    # name                  (function,               group,         help)
    ("collect-market",      (collect_market,         "collect",    "S&P 500 tickers + daily prices (yfinance)")),
    ("collect-financials",  (collect_financials,     "collect",    "Quarterly income/balance/cash-flow statements")),
    ("download-transcripts", (download_transcripts,  "collect",    "Real transcripts from Hugging Face")),
    ("clean",               (clean_transcripts,      "preprocess", "Strip boilerplate, normalise text")),
    ("segment",             (segment_speakers,       "preprocess", "Split management vs analyst speech")),
    ("normalize",           (normalize_financials,   "preprocess", "Clean financials, compute ratios")),
    ("align",               (align_temporal,         "preprocess", "Match calls to prior financials + prices")),
    ("quality",             (quality_report,         "preprocess", "Data-quality report")),
    ("finbert",             (finbert_features,       "features",   "FinBERT sentiment + 768-d embeddings")),
    ("nlp",                 (nlp_features,           "features",   "Loughran-McDonald tone + text statistics")),
    ("integrate",           (integrate_features,     "features",   "Merge everything into one dataset")),
    ("target",              (build_target,           "features",   "3-day abnormal return vs S&P 500 + labels")),
    ("evaluate",            (evaluate,               "model",      "Walk-forward CV with CIs and DeLong tests")),
    ("train",               (train,                  "model",      "Fit the selected model, save the bundle")),
    ("agent",               (agent,                  "model",      "LangGraph run: quality gates -> select -> train")),
    ("legacy-baselines",    (legacy_baselines,       "legacy",     "Original Phase 6 baselines (LR/Ridge/RF)")),
    ("legacy-xgboost",      (legacy_xgboost,         "legacy",     "Original Phase 7 XGBoost experiments")),
    ("legacy-validation",   (legacy_validation,      "legacy",     "Original Phase 8 CV/SHAP/error analysis")),
    ("legacy-feature-agent", (legacy_feature_agent,  "legacy",     "Original Phase 9 feature-discovery agent")),
    ("legacy-strategy-search", (legacy_strategy_search, "legacy",  "Original Phase 10 epsilon-greedy search")),
])

GROUPS = {
    "collect": ["collect-market", "collect-financials", "download-transcripts"],
    "preprocess": ["clean", "segment", "normalize", "align", "quality"],
    "features": ["finbert", "nlp", "integrate", "target"],
    "model": ["evaluate", "train"],
}
# Everything needed to go from raw transcripts on disk to a fresh final dataset.
REBUILD_DATASET = GROUPS["preprocess"] + GROUPS["features"]


def run_stage(name: str, **kwargs) -> bool:
    func, _, _ = STAGES[name]
    print(f"\n━━ {name} ━━")
    ok = bool(func(**kwargs))
    print(f"━━ {name}: {'OK' if ok else 'FAILED'} ━━")
    return ok


def run_many(names) -> bool:
    for name in names:
        if not run_stage(name):
            return False
    return True
