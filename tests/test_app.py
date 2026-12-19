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
