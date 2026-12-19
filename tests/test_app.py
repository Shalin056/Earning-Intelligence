"""Smoke test: every dashboard page renders without an error (FinBERT is not loaded)."""

import pytest
from streamlit.testing.v1 import AppTest


def open_app():
    app = AppTest.from_file("app.py", default_timeout=60)
    app.run()
    return app


def test_app_starts():
    app = open_app()
    assert not app.exception


@pytest.mark.parametrize("page_index", [0, 1, 2, 3])
def test_every_page_renders(page_index):
    app = open_app()
    page_picker = app.sidebar.radio[0]
    page_picker.set_value(page_picker.options[page_index]).run()
    assert not app.exception, f"page {page_picker.options[page_index]} raised an error"


def test_backtest_with_one_ticker_shows_a_note_not_an_error():
    app = open_app()
    page_picker = app.sidebar.radio[0]
    page_picker.set_value("📈 Backtest").run()
    one_ticker = app.multiselect[0].options[0]
    app.multiselect[0].set_value([one_ticker]).run()
    assert not app.exception
    assert any("too few for the charts" in box.value for box in app.info)



def test_feature_names_are_readable():
    from src.inference.feature_names import friendly_name

    assert friendly_name("finbert_pc3") == "FinBERT language pattern 3"
    assert friendly_name("financial_Gross_Profit") == "Gross Profit (financials)"
    assert friendly_name("analyst_lm_negative_count") == "Analyst word-list negative count"
    assert friendly_name("mgmt_sentiment_positive") == "Management FinBERT tone: positive"


def test_analyze_with_an_empty_box_explains_what_to_do():
    app = open_app()                                  # opens on the "Try it" page
    app.main.radio[0].set_value("Paste text").run()   # the transcript-source picker
    app.main.button[0].click().run()
    assert not app.exception
    assert any("paste or upload a transcript first" in box.value for box in app.warning)


def test_missing_model_file_shows_a_message_not_a_crash(monkeypatch, tmp_path):
    import config

    open_app()                                        # loads and caches the real model first
    monkeypatch.setattr(config, "MODEL_BUNDLE_PATH", tmp_path / "no_model.joblib")
    app = open_app()                                  # the cache must notice the file changed
    assert not app.exception
    assert any("No trained model found" in box.value for box in app.error)


def test_finbert_download_failure_shows_a_friendly_error(monkeypatch):
    import streamlit as st

    from src.inference import predictor

    def offline(*args, **kwargs):
        raise OSError("no internet")

    monkeypatch.setattr(predictor.FinBERTEncoder, "__init__", offline)
    st.cache_resource.clear()
    st.cache_data.clear()
    app = open_app()
    app.main.button[0].click().run()                  # Analyze the default sample call
    st.cache_resource.clear()
    st.cache_data.clear()
    assert not app.exception
    assert any("try again in a minute" in box.value for box in app.error)


def test_switching_sample_hides_the_old_result(monkeypatch):
    import numpy as np
    import streamlit as st

    from src.inference import predictor

    def fake_finbert(self, management_text, analyst_text):   # no 440 MB download in tests
        return np.array([0.2, 0.5, 0.3]), None, np.zeros(768, np.float32)

    monkeypatch.setattr(predictor.FinBERTEncoder, "__init__", lambda self, *args, **kwargs: None)
    monkeypatch.setattr(predictor.FinBERTEncoder, "__call__", fake_finbert)
    st.cache_resource.clear()
    st.cache_data.clear()
    app = open_app()
    app.main.button[0].click().run()
    assert any("Verdict" in box.value for box in app.info)        # result for sample 1

    samples = app.main.selectbox[0]
    samples.set_value(samples.options[1]).run()
    st.cache_resource.clear()
    st.cache_data.clear()
    assert not app.exception
    assert not any("Verdict" in box.value for box in app.info)    # sample 1's result is gone
