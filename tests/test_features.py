"""Unit tests for the text features and the target (abnormal return vs the S&P 500)."""

import pandas as pd

from src.features.nlp_features import extract_features, text_statistics, tone_scores
from src.features.target_enhancer import add_target


def test_tone_scores_are_shares_of_words():
    scores = tone_scores("Strong growth, but one risk.")   # 5 words: strong, growth | risk
    assert scores["lm_positive"] == 2 / 5
    assert scores["lm_negative"] == 1 / 5
    assert scores["lm_net_sentiment"] == (2 - 1) / 5
    assert tone_scores("")["lm_positive"] == 0                 # no words: no division by zero


def test_text_statistics_handle_empty_text():
    stats = text_statistics("")
    assert stats["word_count"] == 0 and stats["avg_sentence_length"] == 0


def test_divergence_is_management_minus_analyst():
    features = extract_features({"ticker": "X", "quarter": "Q1 2024",
                                 "management_text": "Strong record growth.",
                                 "analyst_text": "Is the decline a risk?"})
    assert features["lm_sentiment_divergence"] == 1.0 - (-2 / 5)
    assert features["mgmt_word_count"] == 3 and features["analyst_word_count"] == 5


def test_target_is_stock_return_minus_index_return_over_the_same_days():
    index = pd.DataFrame({"Date": pd.to_datetime(["2024-05-14", "2024-05-15", "2024-05-20"]),
                          "Close": [99.0, 100.0, 102.0]})
    calls = pd.DataFrame({"market_date_before": ["2024-05-15", "2024-05-15"],
                          "market_date_after": ["2024-05-20", "2024-05-20"],
                          "stock_return_3day": [0.05, 0.01]})
    out = add_target(calls, index)
    assert out["sp500_return_3day"].round(10).tolist() == [0.02, 0.02]
    assert out["abnormal_return"].round(10).tolist() == [0.03, -0.01]
    assert out["label_binary"].tolist() == [1, 0]
