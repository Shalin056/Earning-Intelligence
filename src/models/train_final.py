"""
Train the selected model on all available data and save a self-contained bundle
(models/ecrie_model.joblib) that the dashboard and predictor load.

The bundle holds everything inference needs, so the dashboard works without the
large git-ignored data folder: the fitted pipeline, the feature lists, each
ticker's most recent financial snapshot, and the cross-validated metrics.
"""

from __future__ import annotations

import json
import logging
import platform
from datetime import datetime

import joblib
import numpy as np
import sklearn
import xgboost

from config import EVALUATION_DIR, MODEL_BUNDLE_PATH
from src.evaluation.walk_forward import dataset_groups, load_dataset
from src.models.pipeline import CONFIGS, PRODUCTION_CONFIG, TARGET, build_pipeline

log = logging.getLogger(__name__)

BUNDLE_VERSION = 1


def _evaluation_summary(evaluation_dir) -> dict | None:
    if evaluation_dir is None:
        return None
    path = evaluation_dir / "cv_results.json"
    return json.loads(path.read_text()) if path.exists() else None


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(oof_p, y) -> dict:
    """
    Platt scaling on *out-of-fold* predictions: the raw model is overconfident
    (scores spread 0.35-0.8 while realised hit-rates stay ~0.43-0.55), so the
    dashboard shows calibrated probabilities. Fitting on OOF predictions means
    the calibration itself was learned on data each score's model never saw.
    """
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(C=1e6).fit(_logit(oof_p).reshape(-1, 1), np.asarray(y))
    return {"slope": float(lr.coef_[0, 0]), "intercept": float(lr.intercept_[0])}


def apply_platt(p, calibrator: dict | None):
    if not calibrator:
        return p
    z = calibrator["slope"] * _logit(p) + calibrator["intercept"]
    return 1 / (1 + np.exp(-z))


def latest_financials(df, financial_cols) -> dict:
    """Most recent financial snapshot per ticker (what was known at its latest call)."""
    latest = df.sort_values("transcript_date").groupby("ticker").tail(1)
    table = {}
    for _, row in latest.iterrows():
        values = {c: (None if not np.isfinite(v) else float(v))
                  for c, v in row[financial_cols].astype(float).items()}
        table[row["ticker"]] = {
            "as_of": str(row["transcript_date"].date()),
            "company_name": row.get("company_name") or row["ticker"],
            "values": values,
        }
    return table


def train_final_model(config_name: str | None = None, df=None, save_path=MODEL_BUNDLE_PATH,
                      evaluation_dir=EVALUATION_DIR) -> dict:
    """evaluation_dir=None skips attaching CV metrics (used by tests)."""
    summary = _evaluation_summary(evaluation_dir)
    if config_name is None:
        config_name = summary["production_config"] if summary else PRODUCTION_CONFIG
    config = CONFIGS[config_name]

    df = load_dataset() if df is None else df
    groups = dataset_groups(df)
    y = df[TARGET].to_numpy()
    pipe = build_pipeline(config, groups, y)
    pipe.fit(df, y)

    cv = None
    oof_reference = None
    calibrator = None
    if summary and config_name in summary["configs"]:
        cv = summary["configs"][config_name]
        oof_path = evaluation_dir / "oof_predictions.csv"
        col = f"p_{config_name}"
        if oof_path.exists():
            import pandas as pd

            oof = pd.read_csv(oof_path, usecols=[col, TARGET]).dropna()
            oof_reference = np.sort(oof[col].to_numpy())
            calibrator = fit_platt(oof[col].to_numpy(), oof[TARGET].to_numpy())

    bundle = {
        "bundle_version": BUNDLE_VERSION,
        "config": config_name,
        "learner": config.learner,
        "pipeline": pipe,
        "groups": groups,
        "ticker_financials": latest_financials(df, groups["financial"]),
        "oof_reference": oof_reference,  # for "how unusual is this score" percentiles
        "calibrator": calibrator,        # Platt scaling fitted on out-of-fold predictions
        "cv_metrics": cv,
        "gate_passed": summary.get("gate_passed") if summary else None,
        "training": {
            "rows": len(df),
            "tickers": int(df.ticker.nunique()),
            "date_min": str(df.transcript_date.min().date()),
            "date_max": str(df.transcript_date.max().date()),
            "positive_rate": float(y.mean()),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                         "xgboost": xgboost.__version__},
        },
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, save_path, compress=3)
    size_kb = save_path.stat().st_size / 1024
    log.info("Trained '%s' on %s calls -> %s (%.0f KB)", config_name, f"{len(df):,}", save_path,
             size_kb)
    return bundle
