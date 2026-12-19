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
