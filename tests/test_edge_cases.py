"""Edge cases: bad user input and degenerate data must fail clearly, never silently."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.stats import bootstrap_auc
from src.evaluation.walk_forward import walk_forward_folds
from src.inference.input_check import MAX_CHARS, check_transcript, read_upload
from src.inference.predictor import clean_ticker
from tests.conftest import SAMPLE_TRANSCRIPT

ENGLISH_TEXT = SAMPLE_TRANSCRIPT  # a short but real-looking call (~380 words)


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


@pytest.mark.parametrize("text", [
    "the " * 2000,                                                          # one word
    "We grew revenue and our margin is strong this year. " * 60,            # one sentence
])
def test_repeated_text_is_rejected(text):
    with pytest.raises(ValueError, match="repeats"):
        check_transcript(text)


def test_html_table_and_entities_are_cleaned():
    page = f"<table><tr><td>{ENGLISH_TEXT}</td></tr></table> AT&amp;T &#39;24"
    text, warnings = check_transcript(page)
    assert "<" not in text and "&amp;" not in text and "AT&T '24" in text
    assert any("HTML" in w for w in warnings)


def test_invisible_control_characters_are_removed():
    text, _ = check_transcript(ENGLISH_TEXT.replace(" ", "\x00 "))
    assert "\x00" not in text


def test_pasted_json_sample_is_read():
    import json

    text, warnings = check_transcript(json.dumps({"ticker": "TOY", "full_text": ENGLISH_TEXT}))
    assert text == ENGLISH_TEXT
    assert any("JSON" in w for w in warnings)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_uploaded_files_in_common_encodings_are_read(encoding):
    original = "Management said: “revenue grew” – café " + ENGLISH_TEXT
    if encoding == "cp1252":
        original = original.replace("“", '"').replace("”", '"')  # stay inside cp1252
    assert read_upload(original.encode(encoding)) == original


@pytest.mark.parametrize("raw, expected", [(" ibm ", "IBM"), ("aapl", "AAPL"), (None, ""), ("", "")])
def test_ticker_spacing_and_case_are_ignored(raw, expected):
    assert clean_ticker(raw) == expected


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
