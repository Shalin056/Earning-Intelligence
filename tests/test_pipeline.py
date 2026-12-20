import numpy as np
import pytest

from src.evaluation.walk_forward import constant_columns
from src.models.pipeline import (
    CANDIDATE_LADDER,
    CONFIGS,
    LEAK_COLUMNS,
    FeatureBuilder,
    build_pipeline,
    feature_groups,
    passes_gate,
    select_config,
)


def test_feature_groups_never_contain_leakage(toy_df):
    groups = feature_groups(toy_df.columns, constant_columns(toy_df))
    used = {column for columns in groups.values() for column in columns}
    assert not used & LEAK_COLUMNS
    assert "price_after_earnings" not in used and "label_binary" not in used
    assert "total_management_words" not in used  # constant columns dropped
    assert len(groups["embedding"]) == 768
    assert groups["financial"] == ["financial_ROE", "financial_Total_Revenue"]


def test_feature_builder_imputes_and_compresses(toy_df):
    groups = feature_groups(toy_df.columns, constant_columns(toy_df))
    fb = FeatureBuilder(tuple(groups["financial"] + groups["text"]), tuple(groups["embedding"]), 4)
    x = fb.fit(toy_df).transform(toy_df)
    assert x.shape == (len(toy_df), len(groups["financial"]) + len(groups["text"]) + 4)
    assert np.isfinite(x).all()
    assert fb.feature_names_[-4:] == ["finbert_pc1", "finbert_pc2", "finbert_pc3", "finbert_pc4"]


def test_feature_builder_handles_unseen_missing_columns(toy_df):
    groups = feature_groups(toy_df.columns, constant_columns(toy_df))
    fb = FeatureBuilder(tuple(groups["financial"]), (), None).fit(toy_df)
    x = fb.transform(toy_df.drop(columns=["financial_ROE"]).head(3))
    assert np.isfinite(x).all()  # missing column -> training median


@pytest.mark.parametrize("name", ["full_pca_logreg", "full_pca_xgb", "financial_logreg"])
def test_pipelines_learn_signal(toy_df, name):
    from sklearn.metrics import roc_auc_score

    groups = feature_groups(toy_df.columns, constant_columns(toy_df))
    train, test = toy_df.iloc[:200], toy_df.iloc[200:]
    pipe = build_pipeline(CONFIGS[name], groups, train["label_binary"])
    pipe.fit(train, train["label_binary"])
    auc = roc_auc_score(test["label_binary"], pipe.predict_proba(test)[:, 1])
    if name == "financial_logreg":
        assert 0.3 < auc < 0.7  # financial columns are pure noise in the toy data
    else:
        assert auc > 0.7  # tone column carries real signal


def test_gate_requires_ci_above_coin_flip():
    assert passes_gate({"auc": 0.53, "ci_low": 0.51}, min_auc=0.52)
    assert not passes_gate({"auc": 0.53, "ci_low": 0.49}, min_auc=0.52)
    assert not passes_gate({"auc": 0.515, "ci_low": 0.505}, min_auc=0.52)


def test_select_config_follows_ladder_not_best_score():
    results = {
        CANDIDATE_LADDER[0]: {"pooled": {"auc": 0.51, "ci_low": 0.49}},
        CANDIDATE_LADDER[1]: {"pooled": {"auc": 0.53, "ci_low": 0.51}},
        CANDIDATE_LADDER[2]: {"pooled": {"auc": 0.56, "ci_low": 0.54}},
    }
    assert select_config(results) == (CANDIDATE_LADDER[1], True)
    failing = {k: {"pooled": {"auc": v, "ci_low": 0.4}} for k, v in
               zip(CANDIDATE_LADDER, [0.50, 0.515, 0.51, 0.505], strict=True)}
    assert select_config(failing) == (CANDIDATE_LADDER[1], False)


def test_feature_builder_learns_clipping_from_training_rows_only():
    import pandas as pd

    train = pd.DataFrame({"financial_x": np.arange(101, dtype=float)})   # 0 .. 100
    test = pd.DataFrame({"financial_x": [1e12, -1e12, np.nan]})
    fb = FeatureBuilder(("financial_x",), (), None).fit(train)
    x = fb.transform(test)[:, 0]
    assert x[0] == 99.0 and x[1] == 1.0   # clipped to the training 1st / 99th percentile
    assert x[2] == 50.0                   # missing -> training median


def test_revenue_falls_back_to_operating_revenue():
    import pandas as pd

    from src.data_collection.financial_statements import INCOME_ITEMS, pick_items

    income = pd.DataFrame({"Ticker": ["A", "A"], "Date": ["2025-03-31", "2025-06-30"],
                           "Total Revenue": [100.0, None], "Operating Revenue": [99.0, 120.0]})
    picked = pick_items(income, INCOME_ITEMS)
    assert picked["Total_Revenue"].tolist() == [100.0, 120.0]   # reported value first, then fallback
    assert picked["Net_Income"].isna().all()                    # not reported -> empty
