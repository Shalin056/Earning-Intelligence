"""
Real inference for a single earnings-call transcript.

Runs the *same* steps as the training pipeline (clean -> segment speakers ->
Loughran-McDonald/text stats -> FinBERT window), adds the ticker's latest known
financials, and scores it with the saved model bundle. Returns the probability
plus a per-feature contribution breakdown, so the dashboard shows real model
output instead of the old seeded mock.
"""

from __future__ import annotations

import os

# transformers otherwise imports TensorFlow if it happens to be installed (slow, unused).
os.environ.setdefault("USE_TF", "0")

from collections.abc import Callable
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from config import EMBEDDING_DIM, FINBERT_MODEL, MODEL_BUNDLE_PATH


# ── Text featurisation ─────────────────────────────────────────────────
class FinBERTEncoder:
    """Lazy FinBERT loader; builds inputs exactly like Phase 3A feature extraction."""

    def __init__(self, model_name: str = FINBERT_MODEL):
        import torch
        import transformers
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        # Full transcripts exceed 512 tokens before windowing; that warning is expected.
        transformers.logging.set_verbosity_error()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        self.device = torch.device("cpu")

    def __call__(self, management_text: str, analyst_text: str):
        from src.features.finbert_extractor import finbert_forward, finbert_inputs

        m_win, a_win = finbert_inputs(self.tokenizer, management_text, analyst_text)
        m_probs, m_emb = finbert_forward(self.model, self.tokenizer, [m_win], self.device)
        a_probs = None
        if a_win is not None:
            a_probs, _ = finbert_forward(self.model, self.tokenizer, [a_win], self.device)
            a_probs = a_probs[0]
        return m_probs[0], a_probs, m_emb[0]


class TranscriptFeaturizer:
    """Raw transcript text -> the text/sentiment/embedding features the model expects."""

    def __init__(self, encoder: Callable[[str, str], tuple] | None = None):
        self._encoder = encoder

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = FinBERTEncoder()
        return self._encoder

    def __call__(self, text: str, ticker: str = "UNKNOWN") -> tuple[dict, dict]:
        from src.data_collection.transcript_download import split_prepared_qa
        from src.preprocessing.speaker_segmenter import segment_transcript
        from src.preprocessing.transcript_cleaner import clean_transcript

        prepared, qa = split_prepared_qa(text)
        raw = {"ticker": ticker, "full_text": text, "prepared_remarks": prepared, "qa_section": qa}
        cleaned = clean_transcript(raw)
        if not cleaned["full_text_cleaned"]:
            raise ValueError("Transcript is empty after cleaning.")
        segmented = segment_transcript(cleaned)
        if segmented is None:
            raise ValueError("Could not segment transcript into speakers.")
        from src.features.finbert_extractor import finbert_feature_dict
        from src.features.nlp_features import extract_features

        nlp = extract_features(segmented)
        mgmt = segmented.get("management_text", "")
        analyst = segmented.get("analyst_text", "")
        if not mgmt.strip() and not analyst.strip():
            mgmt = cleaned["full_text_cleaned"]
        m_probs, a_probs, emb = self.encoder(mgmt, analyst)
        if len(emb) != EMBEDDING_DIM:
            raise ValueError(f"Encoder returned {len(emb)} dims, expected {EMBEDDING_DIM}.")
        features = {k: v for k, v in nlp.items() if k not in ("ticker", "quarter", "date")}
        # Same keys as the aligned training data (from speaker_segmenter)
        features.update({
            "total_management_words": segmented.get("management_word_count", 0),
            "total_analyst_words": segmented.get("analyst_word_count", 0),
            "management_analyst_ratio": segmented.get("management_analyst_ratio", 0),
        })
        features.update(finbert_feature_dict(m_probs, a_probs, emb))

        def tone(p):
            return None if p is None else {"negative": float(p[0]), "neutral": float(p[1]),
                                           "positive": float(p[2])}

        diagnostics = {
            "management_words": segmented.get("management_word_count", 0),
            "analyst_words": segmented.get("analyst_word_count", 0),
            "segmentation": segmented.get("segmentation_method"),
            "finbert": tone(m_probs),            # management tone
            "finbert_analyst": tone(a_probs),
        }
        return features, diagnostics


# ── Prediction ─────────────────────────────────────────────────────────
@dataclass
class Prediction:
    probability: float            # calibrated (Platt, fitted on out-of-fold predictions)
    raw_score: float              # uncalibrated model output; contributions explain this
    percentile: float | None
    ticker: str
    financials_as_of: str | None
    contributions: pd.DataFrame
    diagnostics: dict = field(default_factory=dict)
    model: dict = field(default_factory=dict)


def clean_ticker(ticker: str | None) -> str:
    """' ibm ' -> 'IBM', so spacing and case never hide a company's financials."""
    return (ticker or "").strip().upper()


class EarningsCallPredictor:
    def __init__(self, bundle_path=MODEL_BUNDLE_PATH,
                 featurizer: TranscriptFeaturizer | None = None):
        self.bundle = joblib.load(bundle_path)
        self.pipeline = self.bundle["pipeline"]
        self._featurizer = featurizer

    @property
    def featurizer(self) -> TranscriptFeaturizer:
        """Turns text into features. Created on first use, because loading FinBERT is slow."""
        if self._featurizer is None:
            self._featurizer = TranscriptFeaturizer()
        return self._featurizer

    @featurizer.setter
    def featurizer(self, featurizer: TranscriptFeaturizer) -> None:
        self._featurizer = featurizer      # e.g. one shared, already-loaded copy in the app

    @property
    def known_tickers(self) -> list[str]:
        return sorted(self.bundle["ticker_financials"])

    def financial_features(self, ticker: str) -> tuple[dict, str | None]:
        snap = self.bundle["ticker_financials"].get(clean_ticker(ticker))
        if not snap:
            return {}, None  # pipeline median-imputes missing financials
        return {k: (np.nan if v is None else v) for k, v in snap["values"].items()}, snap["as_of"]

    def predict_features(self, features: dict, ticker: str = "", top_k: int = 12) -> Prediction:
        ticker = clean_ticker(ticker)
        fin, as_of = self.financial_features(ticker)
        row = pd.DataFrame([{**features, **fin}])
        from src.models.train_final import apply_platt

        raw = float(self.pipeline.predict_proba(row)[0, 1])
        prob = float(apply_platt(raw, self.bundle.get("calibrator")))
        ref = self.bundle.get("oof_reference")
        pct = None
        if ref is not None and len(ref):
            pct = float(np.searchsorted(ref, raw) / len(ref) * 100)
        return Prediction(
            probability=prob, raw_score=raw, percentile=pct, ticker=ticker,
            financials_as_of=as_of, contributions=self.contributions(row).head(top_k),
            model={"config": self.bundle["config"], "cv": self.bundle.get("cv_metrics"),
                   "training": self.bundle["training"],
                   "gate_passed": self.bundle.get("gate_passed")},
        )

    def predict_text(self, text: str, ticker: str = "", top_k: int = 12) -> Prediction:
        from src.inference.input_check import check_transcript

        text, warnings = check_transcript(text)  # raises ValueError for unusable input
        features, diagnostics = self.featurizer(text, ticker or "UNKNOWN")
        pred = self.predict_features(features, ticker, top_k)
        if diagnostics.get("segmentation") == "keywords":
            warnings.append("No speaker-by-speaker line breaks were found, so the split between "
                            "management and analyst speech is approximate.")
        pred.diagnostics = {**diagnostics, "warnings": warnings}
        return pred

    def contributions(self, row: pd.DataFrame) -> pd.DataFrame:
        """Additive log-odds contribution of each (transformed) feature for one row."""
        builder = self.pipeline.named_steps["features"]
        model = self.pipeline.named_steps["model"]
        x = builder.transform(row)
        names = builder.feature_names_
        if self.bundle["learner"] == "logreg":
            z = model.named_steps["scale"].transform(x)[0]
            contrib = model.named_steps["clf"].coef_[0] * z
        else:
            import xgboost as xgb

            contrib = model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)[0][:-1]
        out = pd.DataFrame({"feature": names, "value": x[0], "contribution": contrib})
        out["abs"] = out["contribution"].abs()
        return out.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)
