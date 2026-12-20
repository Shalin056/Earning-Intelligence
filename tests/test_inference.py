import numpy as np
import pytest
from conftest import SAMPLE_TRANSCRIPT

from src.data_collection.transcript_download import row_to_record, split_prepared_qa
from src.inference.predictor import EarningsCallPredictor, TranscriptFeaturizer
from src.models.train_final import train_final_model


def stub_encoder(management_text, analyst_text):
    """Deterministic stand-in for FinBERT (no 440 MB model download in tests)."""
    rng = np.random.default_rng(len(management_text))
    analyst = np.array([0.4, 0.4, 0.2]) if analyst_text.strip() else None
    return np.array([0.2, 0.5, 0.3]), analyst, rng.normal(size=768).astype(np.float32)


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
    assert known.diagnostics["segmentation"] == "turns"
    assert known.diagnostics["finbert_analyst"] is not None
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


def test_disclaimers_are_stripped_before_finbert():
    from src.features.finbert_extractor import finbert_feature_dict, strip_disclaimers

    text = ("Today's call contains forward-looking statements. Actual results may differ "
            "materially. Please see our Form 10-K. Revenue grew 12% and margins expanded. "
            "A reconciliation of non-GAAP measures is in the press release. Demand was strong.")
    assert strip_disclaimers(text) == "Revenue grew 12% and margins expanded. Demand was strong."
    f = finbert_feature_dict([0.1, 0.2, 0.7], [0.5, 0.3, 0.2], np.zeros(768))
    assert np.isclose(f["sentiment_divergence"], 0.6 - (-0.3))
    assert f["sentiment_score"] == f["mgmt_sentiment_score"]
    assert np.isnan(finbert_feature_dict([0.1, 0.2, 0.7], None, np.zeros(768))["analyst_sentiment_score"])


def test_finbert_probs_are_reordered_by_label_name():
    """ProsusAI/finbert's head is {0: positive, 1: negative, 2: neutral}; outputs must be [neg, neu, pos]."""
    from types import SimpleNamespace

    import torch

    from src.features.finbert_extractor import finbert_forward

    class FakeModel:
        config = SimpleNamespace(id2label={0: "positive", 1: "negative", 2: "neutral"})

        def __call__(self, **inputs):
            n = inputs["input_ids"].shape[0]
            logits = torch.log(torch.tensor([[0.7, 0.1, 0.2]])).repeat(n, 1)
            hidden = torch.ones(n, inputs["input_ids"].shape[1], 768)
            return SimpleNamespace(logits=logits, hidden_states=[hidden])

    def fake_tokenizer(texts, **_):
        return {"input_ids": torch.ones(len(texts), 4, dtype=torch.long),
                "attention_mask": torch.ones(len(texts), 4, dtype=torch.long)}

    probs, emb = finbert_forward(FakeModel(), fake_tokenizer, ["good quarter"], "cpu")
    assert np.allclose(probs[0], [0.1, 0.2, 0.7])  # negative, neutral, positive
    assert emb.shape == (1, 768)


def test_call_without_qa_section_is_still_scored(toy_df, tmp_path, featurizer):
    path = tmp_path / "bundle.joblib"
    train_final_model("full_pca_logreg", df=toy_df, save_path=path, evaluation_dir=None)
    predictor = EarningsCallPredictor(path, featurizer=featurizer)
    prepared_only = SAMPLE_TRANSCRIPT.split("Question-and-Answer Session")[0]
    pred = predictor.predict_text(prepared_only, "AAA")
    assert 0 < pred.probability < 1
    assert pred.diagnostics["finbert_analyst"] is None   # no analyst speech to read


def test_emoji_and_curly_quotes_do_not_break_scoring(toy_df, tmp_path, featurizer):
    path = tmp_path / "bundle.joblib"
    train_final_model("full_pca_logreg", df=toy_df, save_path=path, evaluation_dir=None)
    predictor = EarningsCallPredictor(path, featurizer=featurizer)
    fancy = SAMPLE_TRANSCRIPT.replace("Thank you.", "Thank you 🚀. “Great” quarter’s results.")
    pred = predictor.predict_text(fancy, "AAA")
    assert 0 < pred.probability < 1
