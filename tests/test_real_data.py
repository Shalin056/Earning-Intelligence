"""
Integrity checks on the real (git-ignored) dataset. They replace the old
verify_phase*.py print scripts and are skipped when the data isn't present.
"""

import json

import pytest

from config import EVALUATION_DIR, FINAL_DATA_DIR, MODEL_BUNDLE_PATH

DATASET = FINAL_DATA_DIR / "final_dataset.csv"
pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="real dataset not available")


@pytest.fixture(scope="module")
def df():
    from src.evaluation.walk_forward import load_dataset

    return load_dataset()


def test_dataset_size_and_coverage(df):
    assert len(df) >= 1000
    assert df["ticker"].nunique() >= 300


def test_label_matches_abnormal_return(df):
    assert ((df["abnormal_return"] > 0).astype(int) == df["label_binary"]).all()


def test_no_lookahead_in_price_window(df):
    assert (df["market_date_before"].pipe(lambda s: s.astype("datetime64[ns]"))
            <= df["transcript_date"]).all()
    assert (df["market_date_after"] > df["transcript_date"]).all()


def test_no_duplicate_calls(df):
    assert not df.duplicated(["ticker", "quarter"]).any()


def test_features_exclude_leakage(df):
    from src.evaluation.walk_forward import dataset_groups
    from src.models.pipeline import LEAK_COLUMNS

    groups = dataset_groups(df)
    used = {column for columns in groups.values() for column in columns}
    assert not used & LEAK_COLUMNS
    assert len(groups["embedding"]) == 768


@pytest.mark.skipif(not MODEL_BUNDLE_PATH.exists(), reason="no trained bundle")
def test_bundle_matches_latest_evaluation():
    import joblib

    bundle = joblib.load(MODEL_BUNDLE_PATH)
    summary = json.loads((EVALUATION_DIR / "cv_results.json").read_text())
    assert bundle["cv_metrics"]["pooled"] == summary["configs"][bundle["config"]]["pooled"]
