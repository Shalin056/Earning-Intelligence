"""Unit tests for the preprocessing helpers: ratios, forward fill, and the no-look-ahead alignment."""

import numpy as np
import pandas as pd

from src.preprocessing.financial_normalizer import add_ratios, fill_forward
from src.preprocessing.temporal_aligner import (
    call_date,
    lookahead_problems,
    match_financials,
    price_window,
)


def test_ratio_with_zero_denominator_is_zero_and_missing_input_stays_missing():
    df = pd.DataFrame({"Net_Income": [10.0, 5.0, np.nan], "Total_Revenue": [40.0, 0.0, 50.0]})
    out = add_ratios(df)
    assert out["Profit_Margin"].iloc[0] == 0.25
    assert out["Profit_Margin"].iloc[1] == 0
    assert np.isnan(out["Profit_Margin"].iloc[2])
    assert "ROE" not in out          # its inputs are absent, so it is skipped


def test_fill_forward_stays_within_one_company_and_only_moves_forward():
    df = pd.DataFrame({
        "Ticker": ["A", "A", "B", "B"],
        "Date": ["2024-01-01", "2024-04-01", "2024-01-01", "2024-04-01"],
        "Cash": [1.0, np.nan, np.nan, 7.0],
    })
    out = fill_forward(df, ["Cash"]).set_index(["Ticker", "Date"])["Cash"]
    assert out[("A", "2024-04-01")] == 1.0               # carried forward
    assert np.isnan(out[("B", "2024-01-01")])            # never filled from a later date or company


def statements(*dates):
    return pd.DataFrame({"Ticker": "X", "Date": pd.to_datetime(list(dates)), "Cash": range(len(dates))})


def test_financial_match_prefers_latest_statement_before_the_call():
    row, kind = match_financials(statements("2024-01-31", "2024-04-30", "2024-07-31"),
                                 pd.Timestamp("2024-05-15"))
    assert kind == "tight" and row["Date"] == pd.Timestamp("2024-04-30")


def test_financial_match_never_uses_a_statement_after_the_call():
    row, kind = match_financials(statements("2024-07-31"), pd.Timestamp("2024-05-15"))
    assert row is None and kind == "no_data"


def test_financial_match_falls_back_then_gives_up_when_too_stale():
    _, kind = match_financials(statements("2024-01-01"), pd.Timestamp("2024-06-01"))   # 152 days
    assert kind == "fallback"
    row, kind = match_financials(statements("2023-01-01"), pd.Timestamp("2024-06-01"))
    assert row is None and kind == "too_stale"
    assert match_financials(None, pd.Timestamp("2024-06-01")) == (None, "no_data")


def test_price_window_uses_close_before_call_and_third_trading_day_after():
    prices = pd.DataFrame({"Date": pd.to_datetime(["2024-05-14", "2024-05-15", "2024-05-16",
                                                   "2024-05-17", "2024-05-20", "2024-05-21"]),
                           "Close": [9.0, 10.0, 11.0, 12.0, 13.0, 14.0]})
    window = price_window(prices, pd.Timestamp("2024-05-15"))
    assert window["price_before"] == 10.0 and window["price_after"] == 13.0
    assert abs(window["return_3day"] - 0.3) < 1e-12
    assert price_window(prices, pd.Timestamp("2024-05-21")) is None     # no prices after the call


def test_call_date_falls_back_to_quarter_end():
    assert call_date({"date": "2024-05-15T00:00:00", "quarter": "Q1 2024"}) == pd.Timestamp("2024-05-15")
    assert call_date({"date": "", "quarter": "Q2 2023"}) == pd.Timestamp("2023-06-30")


def test_lookahead_check_flags_a_statement_dated_after_the_call():
    aligned = pd.DataFrame({"transcript_date": ["2024-05-15"], "financial_date": ["2024-06-30"],
                            "market_date_before": ["2024-05-15"], "market_date_after": ["2024-05-20"]})
    assert lookahead_problems(aligned) == ["1 records: financial statement dated after the call"]
    aligned["financial_date"] = "2024-03-31"
    assert lookahead_problems(aligned) == []


def test_sec_rows_win_and_yahoo_only_fills_missing_quarters():
    from src.preprocessing.financial_normalizer import combine_sources

    sec = pd.DataFrame({"Ticker": ["A", "A"], "Date": ["2023-03-31", "2023-06-30"], "Cash": [1.0, 2.0]})
    yahoo = pd.DataFrame({"Ticker": ["A", "A", "B"],
                          "Date": ["2023-07-01", "2023-12-31", "2023-06-30"],   # A's Jul 1 = Jun 30 quarter
                          "Cash": [99.0, 3.0, 5.0]})
    out = combine_sources(sec, yahoo)
    assert list(zip(out["Ticker"], out["Date"], out["Cash"], strict=True)) == [
        ("A", "2023-03-31", 1.0), ("A", "2023-06-30", 2.0), ("A", "2023-12-31", 3.0),
        ("B", "2023-06-30", 5.0)]
    assert combine_sources(pd.DataFrame(), yahoo).equals(yahoo)    # no SEC file yet: Yahoo only
