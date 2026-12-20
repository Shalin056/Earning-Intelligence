import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.evaluation.stats import bootstrap_auc, delong_test
from src.evaluation.walk_forward import (
    dataset_groups,
    evaluate_config,
    holdout_split,
    walk_forward_folds,
)
from src.models.pipeline import CONFIGS


def test_walk_forward_folds_are_chronological_and_embargoed(toy_df):
    folds = walk_forward_folds(toy_df, n_folds=4)
    assert len(folds) == 4
    seen_test = set()
    for train_idx, test_idx in folds:
        test_start = toy_df.loc[test_idx, "transcript_date"].min()
        assert toy_df.loc[train_idx, "transcript_date"].max() < test_start
        # embargo: no training return window reaches into the test period
        assert (toy_df.loc[train_idx, "market_date_after"] < test_start).all()
        assert not seen_test & set(test_idx)
        seen_test |= set(test_idx)
    # same-day calls never straddle a fold boundary
    blocks = {}
    for k, (_, test_idx) in enumerate(folds):
        for d in toy_df.loc[test_idx, "transcript_date"]:
            blocks.setdefault(d, set()).add(k)
    assert all(len(v) == 1 for v in blocks.values())


def test_holdout_split_is_embargoed(toy_df):
    tr, te = holdout_split(toy_df, 0.3)
    start = toy_df.loc[te, "transcript_date"].min()
    assert (toy_df.loc[tr, "market_date_after"] < start).all()
    assert 0.25 < len(te) / len(toy_df) < 0.35


def test_evaluate_config_produces_oof_and_ci(toy_df):
    folds = walk_forward_folds(toy_df, n_folds=3)
    r = evaluate_config(toy_df, dataset_groups(toy_df), CONFIGS["text_logreg"], folds, n_boot=200)
    assert len(r["fold_aucs"]) == 3
    p = r["pooled"]
    assert p["ci_low"] <= p["auc"] <= p["ci_high"]
    assert p["auc"] > 0.7
    assert np.isnan(r["oof"]).sum() == len(toy_df) - sum(len(t) for _, t in folds)


def test_bootstrap_auc_matches_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = y * 0.3 + rng.uniform(size=500)
    r = bootstrap_auc(y, p, n_boot=300)
    assert np.isclose(r["auc"], roc_auc_score(y, p))
    assert r["ci_low"] < r["auc"] < r["ci_high"]
    assert r["p_value_vs_random"] < 0.01


def test_delong_identical_predictions_has_no_difference():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300)
    p = rng.uniform(size=300)
    r = delong_test(y, p, p)
    assert r["delta"] == 0 and r["p_value"] == 1.0


def test_delong_detects_clearly_better_model():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 800)
    good = y + rng.normal(scale=0.7, size=800)
    weak = y + rng.normal(scale=3.0, size=800)
    r = delong_test(y, good, weak)
    assert np.isclose(r["auc_1"], roc_auc_score(y, good))
    assert np.isclose(r["auc_2"], roc_auc_score(y, weak))
    assert r["delta"] > 0 and r["p_value"] < 0.001


def test_delong_handles_ties():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    p1 = np.array([0.1, 0.4, 0.4, 0.8, 0.4, 0.9, 0.2, 0.4])
    p2 = pd.Series(p1).rank().to_numpy()  # monotone transform: same AUC
    r = delong_test(y, p1, p2)
    assert abs(r["delta"]) < 1e-12
