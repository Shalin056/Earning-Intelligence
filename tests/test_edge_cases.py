"""Edge cases: bad user input and degenerate data must fail clearly, never silently."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.stats import bootstrap_auc
from src.evaluation.walk_forward import walk_forward_folds
from src.inference.input_check import MAX_CHARS, check_transcript
from tests.conftest import SAMPLE_TRANSCRIPT

ENGLISH_TEXT = "We grew revenue and the margin of our business is strong this year. " * 30


# ── Transcript input ────────────────────────────────────────────────────
@pytest.mark.parametrize("text", [None, "", "   \n\n ", "hello", "Revenue grew 10%."])
def test_too_short_input_is_rejected(text):
    with pytest.raises(ValueError, match="too short"):
        check_transcript(text)


@pytest.mark.parametrize("text", [
    "123 456 789 " * 100,                                   # numbers only
    "Les revenus ont augmenté de dix pour cent. " * 60,     # another language
])
def test_non_english_input_is_rejected(text):
    with pytest.raises(ValueError, match="English"):
        check_transcript(text)


def test_html_is_stripped():
    page = f"<html><body><script>alert(1)</script><p>{ENGLISH_TEXT}</p></body></html>"
    text, warnings = check_transcript(page)
    assert "<" not in text and "alert" not in text
    assert any("HTML" in w for w in warnings)


def test_very_long_input_is_cut():
    text, warnings = check_transcript(ENGLISH_TEXT * 200)
    assert len(text) == MAX_CHARS
    assert any("characters" in w for w in warnings)


def test_short_but_valid_input_gets_a_warning():
    text, warnings = check_transcript(ENGLISH_TEXT)
    assert text == ENGLISH_TEXT
    assert any("shorter than 99%" in w for w in warnings)


def test_windows_line_endings_are_normalised():
    text, _ = check_transcript(SAMPLE_TRANSCRIPT.replace("\n", "\r\n"))
    assert "\r" not in text
    assert text == SAMPLE_TRANSCRIPT


# ── Statistics on degenerate data ───────────────────────────────────────
def test_auc_with_one_class_raises_a_clear_error():
    with pytest.raises(ValueError, match="both classes"):
        bootstrap_auc(np.ones(50, int), np.random.rand(50))


def test_walk_forward_needs_enough_dates():
    df = pd.DataFrame({
        "transcript_date": pd.to_datetime(["2024-01-01"] * 10 + ["2024-02-01"] * 10),
        "market_date_after": pd.to_datetime(["2024-01-05"] * 10 + ["2024-02-05"] * 10),
        "label_binary": [0, 1] * 10,
    })
    with pytest.raises(ValueError, match="distinct call dates"):
        walk_forward_folds(df, n_folds=5)


def test_walk_forward_rejects_a_one_outcome_training_window():
    dates = pd.date_range("2024-01-01", periods=12, freq="7D")
    df = pd.DataFrame({
        "transcript_date": dates,
        "market_date_after": dates + pd.Timedelta(days=3),
        "label_binary": [1] * 4 + [0, 1] * 4,   # first window has only "beat" calls
    })
    with pytest.raises(ValueError, match="only one outcome"):
        walk_forward_folds(df, n_folds=5)
