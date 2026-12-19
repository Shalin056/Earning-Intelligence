"""
Step 1c: quarterly financial statements for every ticker, from Yahoo Finance.

Yahoo's quarterly statements often reach back only 4-5 quarters, which leaves
older calls with no financials to match. So each statement is topped up with
any extra periods from the longer quarterly endpoint and from the annual
statements (an annual report also gives a data point for that date).

Output (data/raw/financial/):
    income_statements.csv, balance_sheets.csv, cashflows.csv   raw statements, one row per period
    financial_features.csv   the 28 line items the model uses, one row per ticker and period
    collection_log.csv       which tickers succeeded and which failed
"""

from __future__ import annotations

import logging
import time

import pandas as pd
import yfinance as yf
from tqdm import tqdm

from config import RAW_DATA_DIR
from src.data_collection.market_data import save_collection_log

log = logging.getLogger(__name__)

PAUSE_SECONDS = 0.15   # between tickers, to be polite to Yahoo Finance

# Our feature name -> Yahoo's line-item name, per statement.
INCOME_ITEMS = {
    "Total_Revenue": "Total Revenue", "Gross_Profit": "Gross Profit",
    "Operating_Income": "Operating Income", "Net_Income": "Net Income",
    "EBIT": "EBIT", "EBITDA": "EBITDA", "Operating_Expense": "Operating Expense",
    "Interest_Expense": "Interest Expense", "Tax_Provision": "Tax Provision",
    "Diluted_EPS": "Diluted EPS",
}
BALANCE_ITEMS = {
    "Total_Assets": "Total Assets",
    "Total_Liabilities": "Total Liabilities Net Minority Interest",
    "Total_Equity": "Total Equity Gross Minority Interest",
    "Current_Assets": "Current Assets", "Current_Liabilities": "Current Liabilities",
    "Cash_And_Equivalents": "Cash And Cash Equivalents", "Total_Debt": "Total Debt",
    "Retained_Earnings": "Retained Earnings", "Working_Capital": "Working Capital",
    "Inventories": "Inventory",
}
CASHFLOW_ITEMS = {
    "Operating_Cash_Flow": "Operating Cash Flow", "Investing_Cash_Flow": "Investing Cash Flow",
    "Financing_Cash_Flow": "Financing Cash Flow", "Free_Cash_Flow": "Free Cash Flow",
    "Capital_Expenditure": "Capital Expenditure", "Dividend_Paid": "Cash Dividends Paid",
    "Repurchase_Of_Stock": "Repurchase Of Capital Stock", "Change_In_Cash": "Changes In Cash",
}


# Yahoo sometimes reports a line item under another name; use it when the usual one is missing.
# (Since late 2026 many companies show only "Operating Revenue", no "Total Revenue".)
ALTERNATIVE_NAMES = {"Total Revenue": ["Operating Revenue"]}


def add_new_periods(statement: pd.DataFrame | None, extra: pd.DataFrame | None):
    """Add the period columns of `extra` that `statement` doesn't already have."""
    if statement is None or extra is None or extra.empty:
        return statement
    new_periods = [period for period in extra.columns if period not in statement.columns]
    return pd.concat([statement, extra[new_periods]], axis=1) if new_periods else statement


def to_rows(statement: pd.DataFrame | None, ticker: str) -> pd.DataFrame:
    """Yahoo gives line items as rows and periods as columns; flip to one row per period."""
    rows = pd.DataFrame() if statement is None or statement.empty else statement.T
    rows["Ticker"] = ticker
    rows = rows.reset_index()
    return rows.rename(columns={rows.columns[0]: "Date"})


def optional(fetch):
    """Extra history is a bonus: if Yahoo fails to provide it, carry on without it."""
    try:
        return fetch()
    except Exception as error:  # noqa: BLE001  (any failure here just means less history)
        log.debug("Extra history unavailable: %s", error)
        return None


def download_statements(ticker: str):
    """(income, balance, cash flow) rows for one ticker, or None if there is no income statement."""
    stock = yf.Ticker(ticker)
    income = stock.quarterly_income_stmt
    if income is None or income.empty:
        return None
    balance, cashflow = stock.quarterly_balance_sheet, stock.quarterly_cashflow

    longer_history = optional(lambda: stock.get_income_stmt(freq="quarterly", as_dict=False))
    income = add_new_periods(income, longer_history)
    annual_income = optional(lambda: stock.income_stmt)
    if annual_income is not None and not annual_income.empty:
        income = add_new_periods(income, annual_income)
        balance = add_new_periods(balance, optional(lambda: stock.balance_sheet))
        cashflow = add_new_periods(cashflow, optional(lambda: stock.cashflow))
    return to_rows(income, ticker), to_rows(balance, ticker), to_rows(cashflow, ticker)


def pick_items(statements: pd.DataFrame, items: dict[str, str]) -> pd.DataFrame:
    """Ticker, Date and the chosen line items (empty if Yahoo didn't report one)."""
    picked = statements[["Ticker", "Date"]].copy()
    for name, yahoo_name in items.items():
        column = statements.get(yahoo_name)                  # None if Yahoo didn't report it
        for alternative in ALTERNATIVE_NAMES.get(yahoo_name, []):
            if alternative in statements:
                fallback = statements[alternative]
                column = fallback if column is None else column.fillna(fallback)
        picked[name] = column
    return picked


def extract_features(income: pd.DataFrame, balance: pd.DataFrame,
                     cashflow: pd.DataFrame) -> pd.DataFrame:
    """One row per income-statement period, with the matching balance sheet and cash flow."""
    keys = ["Ticker", "Date"]
    features = pick_items(income, INCOME_ITEMS)
    for statements, items in ((balance, BALANCE_ITEMS), (cashflow, CASHFLOW_ITEMS)):
        matched = pick_items(statements, items).drop_duplicates(keys)   # first row per period
        features = features.merge(matched, on=keys, how="left")
    return features


def run(tickers: list[str]) -> pd.DataFrame:
    incomes, balances, cashflows, succeeded, failed = [], [], [], [], []
    for ticker in tqdm(tickers, desc="Financial statements"):
        try:
            statements = download_statements(ticker)
        except Exception as error:  # noqa: BLE001  (yfinance raises many types; one bad ticker must not stop the run)
            log.warning("%s: %s", ticker, error)
            statements = None
        if statements is None:
            failed.append(ticker)
        else:
            income, balance, cashflow = statements
            incomes.append(income)
            balances.append(balance)
            cashflows.append(cashflow)
            succeeded.append(ticker)
        time.sleep(PAUSE_SECONDS)

    if not incomes:
        raise RuntimeError("No financial statements were downloaded for any ticker.")
    income, balance, cashflow = (pd.concat(parts, ignore_index=True)
                                 for parts in (incomes, balances, cashflows))
    features = extract_features(income, balance, cashflow)

    output_dir = RAW_DATA_DIR / "financial"
    output_dir.mkdir(parents=True, exist_ok=True)
    income.to_csv(output_dir / "income_statements.csv", index=False)
    balance.to_csv(output_dir / "balance_sheets.csv", index=False)
    cashflow.to_csv(output_dir / "cashflows.csv", index=False)
    features.to_csv(output_dir / "financial_features.csv", index=False)
    save_collection_log(output_dir, succeeded, failed)
    log.info("Financial statements: %d of %d tickers, %s periods",
             len(succeeded), len(tickers), f"{len(features):,}")
    return features
