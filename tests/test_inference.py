import numpy as np
import pytest

from conftest import SAMPLE_TRANSCRIPT
from src.data_collection.transcript_download import row_to_record, split_prepared_qa
from src.inference.predictor import EarningsCallPredictor, TranscriptFeaturizer
from src.models.train_final import train_final_model


def stub_encoder(text):
    """Deterministic stand-in for FinBERT (no 440 MB model download in tests)."""
    rng = np.random.default_rng(len(text))
    return np.array([0.2, 0.5, 0.3]), rng.normal(size=768).astype(np.float32)


@pytest.fixture(scope="module")
def featurizer():
    return TranscriptFeaturizer(encoder=stub_encoder)


@pytest.mark.parametrize("config", ["full_pca_logreg", "full_pca_xgb"])
def test_end_to_end_prediction(toy_df, tmp_path, featurizer, config):
    path = tmp_path / "bundle.joblib"
    train_final_model(config, df=toy_df, save_path=path, evaluation_dir=None)
    predictor = EarningsCallPredictor(path, featurizer=featurizer)

    known = predictor.predict_text(SAMPLE_TRANSCRIPT, ticker="aaa")
    unknown = predictor.predict_text(SAMPLE_TRANSCRIPT, ticker="ZZZZ")
    assert 0 < known.probability < 1 and 0 < unknown.probability < 1
    assert known.financials_as_of is not None and unknown.financials_as_of is None
    assert known.diagnostics["analyst_words"] > 0  # Q&A was segmented
    c = known.contributions
    assert {"feature", "value", "contribution"} <= set(c.columns)
    assert c["contribution"].abs().is_monotonic_decreasing


def test_logreg_contributions_reconstruct_the_probability(toy_df, tmp_path, featurizer):
    path = tmp_path / "bundle.joblib"
    train_final_model("full_pca_logreg", df=toy_df, save_path=path, evaluation_dir=None)
    predictor = EarningsCallPredictor(path, featurizer=featurizer)
    features, _ = featurizer(SAMPLE_TRANSCRIPT, "AAA")
    pred = predictor.predict_features(features, "AAA", top_k=10_000)
    intercept = predictor.pipeline.named_steps["model"].named_steps["clf"].intercept_[0]
    logit = intercept + pred.contributions["contribution"].sum()
    assert np.isclose(1 / (1 + np.exp(-logit)), pred.raw_score)
    assert pred.probability == pred.raw_score  # no calibrator without evaluation outputs


def test_platt_calibration_shrinks_overconfident_scores():
    from src.models.train_final import apply_platt, fit_platt

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    # overconfident scores: right direction, far too extreme
    raw = 1 / (1 + np.exp(-(4 * (y - 0.5) * 0.2 + rng.normal(scale=2.0, size=4000))))
    cal = fit_platt(raw, y)
    assert 0 < cal["slope"] < 1
    calibrated = apply_platt(raw, cal)
    assert np.std(calibrated) < np.std(raw)
    assert np.all(np.diff(apply_platt(np.sort(raw), cal)) >= 0)  # ranking preserved


def test_featurizer_rejects_empty_text(featurizer):
    with pytest.raises(ValueError):
        featurizer("   ", "AAA")


def test_split_prepared_qa():
    prepared, qa = split_prepared_qa(SAMPLE_TRANSCRIPT)
    assert "Revenue grew" in prepared and qa.startswith("Question-and-Answer")
    assert split_prepared_qa("no marker here") == ("no marker here", "")


def test_row_to_record_from_hugging_face_schema():
    row = {"symbol": "aapl", "company_name": "Apple Inc.", "quarter": 1, "year": 2024,
           "date": "2024-02-01 17:00:00",
           "structured_content": [{"speaker": "Operator", "text": "Welcome."},
                                  {"speaker": "Tim Cook", "text": "Thanks. Q&A follows."}]}
    rec = row_to_record(row)
    assert rec["ticker"] == "AAPL" and rec["quarter"] == "Q1 2024"
    assert rec["date"] == "2024-02-01" and rec["source"] == "REAL"
    assert "Tim Cook" in rec["full_text"]
    assert row_to_record({"symbol": "X", "quarter": 1, "year": 2024}) is None
