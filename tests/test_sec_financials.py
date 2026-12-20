"""SEC EDGAR facts -> quarterly rows, tested on a small hand-made company."""

import numpy as np
import pytest

from src.data_collection import sec_financials
from src.data_collection.sec_financials import extract_quarters


def fact(end, val, filed, start=None, form="10-Q"):
    row = {"end": end, "val": val, "filed": filed, "form": form}
    if start:
        row["start"] = start
    return row


FACTS = {"facts": {"us-gaap": {
    # Q1 as a quarter, then only year-to-date totals; a later 10-K restates Q1.
    "Revenues": {"units": {"USD": [
        fact("2024-03-31", 100, "2024-04-25", "2024-01-01"),
        fact("2024-06-30", 250, "2024-07-25", "2024-01-01"),
        fact("2024-09-30", 420, "2024-10-25", "2024-01-01"),
        fact("2024-12-31", 600, "2025-02-10", "2024-01-01", form="10-K"),
        fact("2024-03-31", 999, "2025-02-10", "2024-01-01", form="10-K"),   # restated later
        fact("2024-06-30", 5, "2024-07-01", "2024-04-01", form="8-K"),      # not a 10-Q/10-K
    ]}},
    "CostOfRevenue": {"units": {"USD": [
        fact("2024-03-31", 60, "2024-04-25", "2024-01-01"),
        fact("2024-06-30", 150, "2024-07-25", "2024-01-01"),
    ]}},
    "OperatingIncomeLoss": {"units": {"USD": [
        fact("2024-03-31", 25, "2024-04-25", "2024-01-01"),
        fact("2024-06-30", 60, "2024-07-25", "2024-01-01"),
    ]}},
    "NetIncomeLoss": {"units": {"USD": [
        fact("2024-03-31", 10, "2024-04-25", "2024-01-01"),
        fact("2024-06-30", 12, "2024-07-25", "2024-04-01"),
    ]}},
    "EarningsPerShareDiluted": {"units": {"USD/shares": [
        fact("2024-03-31", 0.5, "2024-04-25", "2024-01-01"),
        fact("2024-12-31", 2.0, "2025-02-10", "2024-01-01", form="10-K"),  # full year only
    ]}},
    "PaymentsToAcquirePropertyPlantAndEquipment": {"units": {"USD": [
        fact("2024-03-31", 7, "2024-04-25", "2024-01-01"),
        fact("2024-06-30", 20, "2024-07-25", "2024-01-01"),
    ]}},
    "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [
        fact("2024-03-31", 30, "2024-04-25", "2024-01-01"),
        fact("2024-06-30", 70, "2024-07-25", "2024-01-01"),
    ]}},
    "Assets": {"units": {"USD": [fact("2024-03-31", 1000, "2024-04-25"),
                                 fact("2024-06-30", 1100, "2024-07-25")]}},
    "LiabilitiesAndStockholdersEquity": {"units": {"USD": [fact("2024-03-31", 1000, "2024-04-25")]}},
    "StockholdersEquity": {"units": {"USD": [fact("2024-03-31", 400, "2024-04-25")]}},
    "AssetsCurrent": {"units": {"USD": [fact("2024-03-31", 300, "2024-04-25")]}},
    "LiabilitiesCurrent": {"units": {"USD": [fact("2024-03-31", 120, "2024-04-25")]}},
}}}


@pytest.fixture(scope="module")
def quarters():
    return extract_quarters(FACTS, "TOY").set_index("Date")


def test_quarters_come_from_year_to_date_differences(quarters):
    revenue = quarters["Total_Revenue"]
    assert revenue["2024-03-31"] == 100            # first filing, not the later restatement
    assert revenue["2024-06-30"] == 150            # 250 - 100
    assert revenue["2024-09-30"] == 170            # 420 - 250
    assert revenue["2024-12-31"] == 180            # full year 600 - nine months 420
    assert quarters["Net_Income"]["2024-06-30"] == 12


def test_per_share_values_are_never_differenced(quarters):
    assert quarters["Diluted_EPS"]["2024-03-31"] == 0.5
    assert np.isnan(quarters["Diluted_EPS"]["2024-12-31"])


def test_payments_are_outflows_and_derived_items_add_up(quarters):
    q1, q2 = quarters.loc["2024-03-31"], quarters.loc["2024-06-30"]
    assert q1["Capital_Expenditure"] == -7 and q2["Capital_Expenditure"] == -13
    assert q2["Operating_Cash_Flow"] == 40
    assert q2["Free_Cash_Flow"] == 40 - 13
    assert q1["Total_Liabilities"] == 600          # liabilities-and-equity minus equity
    assert q1["Working_Capital"] == 180
    assert q2["Total_Assets"] == 1100


def test_gross_profit_and_operating_expense_are_derived_when_not_reported(quarters):
    q1, q2 = quarters.loc["2024-03-31"], quarters.loc["2024-06-30"]
    assert q1["Gross_Profit"] == 40 and q2["Gross_Profit"] == 150 - 90      # revenue - cost
    assert q1["Operating_Expense"] == 40 - 25                               # gross profit - operating income


def test_output_has_the_same_columns_as_the_yahoo_file(quarters):
    assert list(quarters.columns) == ["Ticker", *sec_financials.COLUMNS]
    assert len(sec_financials.COLUMNS) == 28


def test_company_without_facts_gives_no_rows():
    assert extract_quarters({"facts": {}}, "NONE").empty


def test_download_refuses_to_run_without_a_contact(monkeypatch):
    monkeypatch.setattr(sec_financials, "SEC_CONTACT", "")
    with pytest.raises(RuntimeError, match="ECRIE_SEC_CONTACT"):
        sec_financials.sec_session()
