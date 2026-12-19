"""
One feature/model pipeline shared by evaluation, final training and inference.

Everything that learns from data (median imputation, scaling, the PCA that
compresses the 768-d FinBERT embedding) lives inside a scikit-learn Pipeline,
so it is re-fitted on each training fold only. That is what keeps the
cross-validation honest.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import EMBEDDING_PCA_COMPONENTS, RANDOM_SEED

# Columns that must never be used as features: identifiers, dates, the target
# and anything only known after the call (post-call price => direct leakage).
LEAK_COLUMNS = {
    "stock_return_3day", "sp500_return_3day", "abnormal_return",
    "label_binary", "label_median", "label_tertile",
    "price_before_earnings", "price_after_earnings",
    "market_date_before", "market_date_after",
    "is_temporally_valid", "alignment_timestamp",
    "ticker", "company_name", "quarter", "date",
    "transcript_date", "financial_date", "fiscal_year", "fiscal_quarter",
    "financial_date_diff_days", "financial_match_type",
}
TARGET = "label_binary"  # 1 if 3-day abnormal return (stock - S&P 500) > 0


def feature_groups(columns, constant_cols=()) -> dict[str, list[str]]:
    """Split dataset columns into financial / text / embedding feature groups."""
    usable = [c for c in columns if c not in LEAK_COLUMNS and c not in set(constant_cols)]
    embedding = sorted(c for c in usable if c.startswith("embedding_"))
    financial = sorted(c for c in usable if c.startswith("financial_"))
    text = sorted(c for c in usable if c not in set(embedding) | set(financial))
    return {"financial": financial, "text": text, "embedding": embedding}


@dataclass(frozen=True)
class ModelConfig:
    """A named, fully specified experiment: which features + which learner."""

    name: str
    groups: tuple[str, ...]            # subset of {"financial", "text", "embedding"}
    learner: str                       # "xgb" | "logreg"
    pca_components: int | None = None  # compress embeddings; None = raw 768 dims

    @property
    def uses_embeddings(self) -> bool:
        return "embedding" in self.groups


# The experiment grid. Declared up-front (not chosen after peeking at the test data).
CONFIGS = {
    c.name: c
    for c in [
        ModelConfig("financial_logreg", ("financial",), "logreg"),
        ModelConfig("financial_xgb", ("financial",), "xgb"),
        ModelConfig("text_logreg", ("text",), "logreg"),
        ModelConfig("text_xgb", ("text",), "xgb"),
        ModelConfig("combined_logreg", ("financial", "text"), "logreg"),
        ModelConfig("combined_xgb", ("financial", "text"), "xgb"),
        ModelConfig("full_raw768_xgb", ("financial", "text", "embedding"), "xgb"),
        ModelConfig("full_pca_logreg", ("financial", "text", "embedding"), "logreg",
                    EMBEDDING_PCA_COMPONENTS),
        ModelConfig("full_pca_xgb", ("financial", "text", "embedding"), "xgb",
                    EMBEDDING_PCA_COMPONENTS),
    ]
}
# Pre-declared order in which the model is chosen: the first config that passes
# the quality gate wins. It starts with the original project's design (XGBoost
# on every modality) and falls back to simpler, more regularised learners. The
# order is fixed in advance so the choice isn't "best of N after peeking".
CANDIDATE_LADDER = ["full_pca_xgb", "full_pca_logreg", "combined_logreg", "text_logreg"]
PRODUCTION_CONFIG = CANDIDATE_LADDER[0]
BASELINE_CONFIG = "financial_logreg"


def passes_gate(pooled: dict, min_auc: float | None = None) -> bool:
    """Quality gate: AUC above the bar AND 95% CI excludes a coin flip."""
    from config import BASELINE_ROC_AUC_THRESHOLD

    min_auc = BASELINE_ROC_AUC_THRESHOLD if min_auc is None else min_auc
    return pooled["auc"] >= min_auc and pooled["ci_low"] > 0.5


def select_config(results: dict, ladder=CANDIDATE_LADDER) -> tuple[str, bool]:
    """First ladder config that passes the gate; else the ladder's best AUC (gate failed)."""
    for name in ladder:
        if name in results and passes_gate(results[name]["pooled"]):
            return name, True
    evaluated = [n for n in ladder if n in results]
    best = max(evaluated, key=lambda n: results[n]["pooled"]["auc"])
    return best, False


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """
    DataFrame -> numeric matrix. Everything it learns comes from the training rows only:
      * the 1st / 99th percentile of each column (extreme values are clipped to them)
      * the median of each column (fills missing values)
      * the PCA that compresses the 768-d FinBERT embedding
    """

    def __init__(self, tabular_cols=(), embedding_cols=(), pca_components=None):
        self.tabular_cols = tabular_cols
        self.embedding_cols = embedding_cols
        self.pca_components = pca_components

    @staticmethod
    def _numeric(df: pd.DataFrame, cols) -> np.ndarray:
        if not cols:
            return np.empty((len(df), 0))
        x = df.reindex(columns=list(cols)).apply(pd.to_numeric, errors="coerce")
        x = x.to_numpy(dtype=float)
        x[~np.isfinite(x)] = np.nan
        # Winsorise extreme magnitudes (some raw financial line items are ~1e11).
        return np.clip(x, -1e12, 1e12)

    def fit(self, X: pd.DataFrame, y=None):
        tab = self._numeric(X, self.tabular_cols)
        self.medians_ = np.array([])
        self.low_, self.high_ = np.array([]), np.array([])
        if tab.size:
            with warnings.catch_warnings():  # an all-empty column gives NaN; handled below
                warnings.simplefilter("ignore", RuntimeWarning)
                self.medians_ = np.nan_to_num(np.nanmedian(tab, axis=0), nan=0.0)
                low, high = np.nanpercentile(tab, [1, 99], axis=0)
            self.low_ = np.nan_to_num(low, nan=-np.inf)   # no data -> no clipping
            self.high_ = np.nan_to_num(high, nan=np.inf)
        self.pca_ = None
        if self.embedding_cols and self.pca_components:
            emb = self._fill(self._numeric(X, self.embedding_cols), None)
            self.emb_scaler_ = StandardScaler().fit(emb)
            self.pca_ = PCA(self.pca_components, random_state=RANDOM_SEED).fit(
                self.emb_scaler_.transform(emb))
        names = list(self.tabular_cols)
        if self.embedding_cols:
            names += ([f"finbert_pc{i + 1}" for i in range(self.pca_components)]
                      if self.pca_components else list(self.embedding_cols))
        self.feature_names_ = names
        return self

    def _fill(self, x: np.ndarray, medians) -> np.ndarray:
        if medians is None:
            medians = np.nan_to_num(np.nanmedian(x, axis=0), nan=0.0)
        idx = np.where(np.isnan(x))
        x = x.copy()
        x[idx] = np.take(medians, idx[1])
        return x

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        parts = []
        if self.tabular_cols:
            tab = np.clip(self._numeric(X, self.tabular_cols), self.low_, self.high_)
            parts.append(self._fill(tab, self.medians_))
        if self.embedding_cols:
            emb = np.nan_to_num(self._numeric(X, self.embedding_cols), nan=0.0)
            if self.pca_ is not None:
                emb = self.pca_.transform(self.emb_scaler_.transform(emb))
            parts.append(emb)
        return np.hstack(parts) if parts else np.empty((len(X), 0))

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)


def make_learner(kind: str, pos_weight: float = 1.0):
    if kind == "logreg":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=0.05, max_iter=5000)),
        ])
    if kind == "xgb":
        from xgboost import XGBClassifier

        # Deliberately conservative: shallow trees, strong regularisation,
        # because the signal-to-noise ratio of 3-day returns is very low.
        return XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.5, min_child_weight=5,
            reg_lambda=5.0, scale_pos_weight=pos_weight,
            eval_metric="auc", random_state=RANDOM_SEED, n_jobs=-1,
        )
    raise ValueError(f"unknown learner {kind!r}")


def build_pipeline(config: ModelConfig, groups: dict[str, list[str]], y=None) -> Pipeline:
    tabular = [c for g in ("financial", "text") if g in config.groups for c in groups[g]]
    embedding = groups["embedding"] if config.uses_embeddings else []
    pos_weight = 1.0
    if y is not None and config.learner == "xgb":
        y = np.asarray(y)
        pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    return Pipeline([
        ("features", FeatureBuilder(tuple(tabular), tuple(embedding), config.pca_components)),
        ("model", make_learner(config.learner, pos_weight)),
    ])
