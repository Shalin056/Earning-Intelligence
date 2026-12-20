"""
Central configuration for ECRIE (Earnings Call & Risk Intelligence Engine).

All data paths can be redirected with the ECRIE_DATA_DIR environment variable, so
the (large, git-ignored) data folder can live anywhere on disk.
"""

import os
import sys
from pathlib import Path

# Windows consoles default to cp1252 and crash on emoji in log output.
if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent

# Private settings (such as the SEC contact below) go in a local .env file,
# one KEY=value per line. Git ignores it, so they never reach the public repo.
_env_file = PROJECT_ROOT / ".env"
if _env_file.exists():
    for _line in _env_file.read_text(encoding="utf-8-sig").splitlines():   # -sig: Windows BOM
        _key, _sep, _value = _line.partition("=")
        if _sep and not _line.lstrip().startswith("#"):
            os.environ.setdefault(_key.strip(), _value.strip())
DATA_DIR = Path(os.environ.get("ECRIE_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"
FINAL_DATA_DIR = DATA_DIR / "final"

SRC_DIR = PROJECT_ROOT / "src"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = PROJECT_ROOT / "logs"

# Trained model bundle used by the dashboard / predictor.
MODEL_BUNDLE_PATH = MODELS_DIR / "ecrie_model.joblib"
EVALUATION_DIR = RESULTS_DIR / "evaluation"

# ── Data collection ────────────────────────────────────────────────────
START_DATE = "2016-01-01"
END_DATE = "2026-02-19"
TARGET_COMPANIES = 500  # S&P 500
TRANSCRIPT_DATASET = "Bose345/sp500_earnings_transcripts"  # Hugging Face
# SEC EDGAR asks every automated client to identify itself: "Name email@example.com".
# Set it in .env (see above); it is only sent to sec.gov.
SEC_CONTACT = os.environ.get("ECRIE_SEC_CONTACT", "")

# ── Modelling ──────────────────────────────────────────────────────────
RANDOM_SEED = 42
TEST_SIZE = 0.30
CV_FOLDS = 5
EMBEDDING_PCA_COMPONENTS = 16  # 768-d FinBERT embedding -> 16 components

# ── FinBERT ────────────────────────────────────────────────────────────
FINBERT_MODEL = "ProsusAI/finbert"
MAX_LENGTH = 512
EMBEDDING_DIM = 768

# ── Features / target ──────────────────────────────────────────────────
FINANCIAL_FEATURES_COUNT = 28
ABNORMAL_RETURN_WINDOW = 3  # trading days after the call

# ── Quality gates (used by the LangGraph orchestrator) ─────────────────
PARSING_SUCCESS_THRESHOLD = 0.80
MIN_DATASET_ROWS = 1000
MIN_EMBEDDING_DIMS = 768
SPLIT_RATIO_RANGE = (0.65, 0.75)
BASELINE_ROC_AUC_THRESHOLD = 0.52  # "better than a coin flip" bar for CV AUC
MAX_RETRIES = 2

# ── Logging ────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

PROJECT_TITLE = "Earnings Call and Risk Intelligence Engine"
