"""
Step 1d: quarterly financial statements from SEC EDGAR (free, no account or key).

Yahoo Finance only reaches back about five quarters, and its older rows are
annual totals. EDGAR keeps every quarterly (10-Q) and annual (10-K) report a
company has filed in machine-readable form ("company facts"), so it gives true
quarterly figures for the whole period the transcripts cover.

How a quarter's numbers are built from the filings:
  * balance-sheet items are values on the quarter's last day;
  * income and cash-flow items cover the quarter. Filings often give only a
    year-to-date total (cash flows) or the full year (Q4), so a quarter is
    the difference between two year-to-date totals that start on the same day;
  * when a figure was filed more than once (restated later), the first filing
    is used: that is what was known at the time.

SEC asks every automated client to identify itself with a name and an email,
set as ECRIE_SEC_CONTACT in a local .env file (see config.py).

Output (data/raw/financial/):
    sec/<TICKER>.json.gz        each company's facts as downloaded (lets the
                                extraction be rerun without downloading again)
    sec_financial_features.csv  the same 28 line items as the Yahoo file, one row per quarter
"""

from __future__ import annotations

import gzip
import json
import logging
import time

import pandas as pd
import requests
from tqdm import tqdm

from config import RAW_DATA_DIR, SEC_CONTACT

log = logging.getLogger(__name__)

TICKER_LIST_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
PAUSE_SECONDS = 0.15          # SEC allows at most 10 requests a second
QUARTER_DAYS = (80, 100)      # how long a fiscal quarter can be (52/53-week years vary)
FOLDER = RAW_DATA_DIR / "financial" / "sec"

# Our column -> EDGAR tags to try, in order (companies use different tags for the same item).
DURATION_TAGS = {             # amounts over a period: income statement and cash flows
    "Total_Revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                      "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                      "RevenuesNetOfInterestExpense"],
    "Gross_Profit": ["GrossProfit"],
    "Cost_Of_Revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "Operating_Income": ["OperatingIncomeLoss"],
    "Net_Income": ["NetIncomeLoss"],
    "Pretax_Income": [
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
    "Depreciation": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
                     "DepreciationAmortizationAndAccretionNet"],
    "Operating_Expense": ["OperatingExpenses"],
    "Interest_Expense": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"],
    "Tax_Provision": ["IncomeTaxExpenseBenefit"],
    "Operating_Cash_Flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "Investing_Cash_Flow": ["NetCashProvidedByUsedInInvestingActivities"],
    "Financing_Cash_Flow": ["NetCashProvidedByUsedInFinancingActivities"],
    "Capital_Expenditure": ["PaymentsToAcquirePropertyPlantAndEquipment",
                            "PaymentsToAcquireProductiveAssets"],
    "Dividend_Paid": ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"],
    "Repurchase_Of_Stock": ["PaymentsForRepurchaseOfCommonStock"],
    "Change_In_Cash": [
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseExcludingExchangeRateEffect",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect",
        "CashAndCashEquivalentsPeriodIncreaseDecrease"],
}
PER_SHARE_TAGS = {"Diluted_EPS": ["EarningsPerShareDiluted"]}   # not additive: quarters only
INSTANT_TAGS = {              # values on a date: balance sheet
    "Total_Assets": ["Assets"],
    "Total_Liabilities": ["Liabilities"],
    "Total_Equity": ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
                     "StockholdersEquity"],
    "Liabilities_And_Equity": ["LiabilitiesAndStockholdersEquity"],
    "Current_Assets": ["AssetsCurrent"],
    "Current_Liabilities": ["LiabilitiesCurrent"],
    "Cash_And_Equivalents": ["CashAndCashEquivalentsAtCarryingValue", "Cash"],
    "Long_Term_Debt": ["LongTermDebt"],
    "Long_Term_Debt_Noncurrent": ["LongTermDebtNoncurrent"],
    "Debt_Current": ["LongTermDebtCurrent", "DebtCurrent"],
    "Short_Term_Borrowings": ["ShortTermBorrowings", "CommercialPaper"],
    "Retained_Earnings": ["RetainedEarningsAccumulatedDeficit"],
    "Inventories": ["InventoryNet"],
}
COLUMNS = ["Total_Revenue", "Gross_Profit", "Operating_Income", "Net_Income", "EBIT", "EBITDA",
           "Operating_Expense", "Interest_Expense", "Tax_Provision", "Diluted_EPS",
           "Total_Assets", "Total_Liabilities", "Total_Equity", "Current_Assets",
           "Current_Liabilities", "Cash_And_Equivalents", "Total_Debt", "Retained_Earnings",
           "Working_Capital", "Inventories", "Operating_Cash_Flow", "Investing_Cash_Flow",
           "Financing_Cash_Flow", "Free_Cash_Flow", "Capital_Expenditure", "Dividend_Paid",
           "Repurchase_Of_Stock", "Change_In_Cash"]


# ── Download ───────────────────────────────────────────────────────────
def sec_session() -> requests.Session:
    if not SEC_CONTACT:
        raise RuntimeError("SEC EDGAR needs a contact. Add a line like "
                           "'ECRIE_SEC_CONTACT=Your Name you@example.com' to the .env file "
                           "in the project folder.")
    session = requests.Session()
    session.headers["User-Agent"] = SEC_CONTACT
    return session


def ticker_to_cik(session: requests.Session) -> dict[str, int]:
    """SEC's company number for every listed ticker ('BRK.B' is stored as 'BRK-B', as we do)."""
    response = session.get(TICKER_LIST_URL, timeout=30)
    response.raise_for_status()
    return {row["ticker"].replace(".", "-"): int(row["cik_str"])
            for row in response.json().values()}


def download_facts(tickers: list[str]) -> tuple[list[str], list[str]]:
    """Save each company's facts to FOLDER (skipping ones already there). Returns (done, failed)."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    session = sec_session()
    ciks = ticker_to_cik(session)
    done, failed = [], []
    for ticker in tqdm(tickers, desc="SEC EDGAR"):
        path = FOLDER / f"{ticker}.json.gz"
        if path.exists():
            done.append(ticker)
            continue
        if ticker not in ciks:
            log.warning("%s: not in SEC's ticker list", ticker)
            failed.append(ticker)
            continue
        try:
            response = session.get(FACTS_URL.format(cik=ciks[ticker]), timeout=60)
            response.raise_for_status()
        except requests.RequestException as error:
            log.warning("%s: download failed (%s)", ticker, error)
            failed.append(ticker)
            continue
        path.write_bytes(gzip.compress(response.content))
        done.append(ticker)
        time.sleep(PAUSE_SECONDS)
    return done, failed


def load_facts(ticker: str) -> dict:
    return json.loads(gzip.decompress((FOLDER / f"{ticker}.json.gz").read_bytes()))


# ── Facts -> quarterly values ──────────────────────────────────────────
def tag_facts(facts: dict, tag: str) -> pd.DataFrame:
    """Every reported value of one US-GAAP tag, keeping the first filing of each period."""
    units = facts.get("facts", {}).get("us-gaap", {}).get(tag, {}).get("units", {})
    rows = [row for values in units.values() for row in values
            if row.get("form", "").startswith(("10-Q", "10-K"))]
    if not rows:
        return pd.DataFrame(columns=["start", "end", "val", "filed"])
    df = pd.DataFrame(rows)
    if "start" not in df:
        df["start"] = None
    df = df.sort_values("filed").drop_duplicates(["start", "end"], keep="first")
    return df[["start", "end", "val", "filed"]]


def quarterly_values(df: pd.DataFrame, allow_differences: bool = True) -> pd.Series:
    """Quarter-end date -> value, from quarter-long facts or differences of year-to-date facts."""
    if df.empty:
        return pd.Series(dtype=float)
    df = df.dropna(subset=["start"]).assign(start=lambda d: pd.to_datetime(d["start"]),
                                            end=lambda d: pd.to_datetime(d["end"]))
    days = (df["end"] - df["start"]).dt.days
    low, high = QUARTER_DAYS
    quarters = df[(days >= low) & (days <= high)].set_index("end")["val"]
    values = quarters[~quarters.index.duplicated()].to_dict()
    if allow_differences:
        # Two totals from the same start date, one quarter apart: their difference is that quarter.
        for _, same_start in df.groupby("start"):
            same_start = same_start.sort_values("end")
            ends, totals = same_start["end"].tolist(), same_start["val"].tolist()
            for i in range(1, len(ends)):
                gap = (ends[i] - ends[i - 1]).days
                if low <= gap <= high and ends[i] not in values:
                    values[ends[i]] = totals[i] - totals[i - 1]
    return pd.Series(values, dtype=float).sort_index()


def instant_values(df: pd.DataFrame) -> pd.Series:
    """Date -> value for balance-sheet facts."""
    if df.empty:
        return pd.Series(dtype=float)
    values = df.assign(end=pd.to_datetime(df["end"])).drop_duplicates("end").set_index("end")["val"]
    return values.astype(float).sort_index()


def first_available(facts: dict, tags: list[str], build) -> pd.Series:
    """Combine the tags in order: a later tag only fills dates the earlier ones lack."""
    combined = pd.Series(dtype=float)
    for tag in tags:
        series = build(tag_facts(facts, tag))
        combined = combined.combine_first(series) if not combined.empty else series
    return combined


def extract_quarters(facts: dict, ticker: str) -> pd.DataFrame:
    """One row per fiscal quarter with our 28 columns (NaN where the company doesn't report it)."""
    raw = {name: first_available(facts, tags, quarterly_values)
           for name, tags in DURATION_TAGS.items()}
    raw |= {name: first_available(facts, tags, lambda d: quarterly_values(d, False))
            for name, tags in PER_SHARE_TAGS.items()}
    quarter_ends = sorted(set().union(*(s.index for s in raw.values())))
    raw |= {name: first_available(facts, tags, instant_values)
            for name, tags in INSTANT_TAGS.items()}
    if not quarter_ends:
        return pd.DataFrame(columns=["Ticker", "Date", *COLUMNS])
    q = pd.DataFrame(raw).reindex(quarter_ends)

    out = pd.DataFrame(index=q.index)
    for name in ["Total_Revenue", "Operating_Income", "Net_Income",
                 "Interest_Expense", "Tax_Provision", "Diluted_EPS",
                 "Total_Assets", "Current_Assets", "Current_Liabilities", "Cash_And_Equivalents",
                 "Retained_Earnings", "Inventories", "Operating_Cash_Flow",
                 "Investing_Cash_Flow", "Financing_Cash_Flow", "Change_In_Cash"]:
        out[name] = q[name]
    out["Total_Equity"] = q["Total_Equity"]
    # Not every company reports these: derive them the way Yahoo does.
    out["Gross_Profit"] = q["Gross_Profit"].fillna(q["Total_Revenue"] - q["Cost_Of_Revenue"])
    out["Operating_Expense"] = q["Operating_Expense"].fillna(
        out["Gross_Profit"] - q["Operating_Income"])
    # Many companies don't report total liabilities: it is liabilities-and-equity minus equity.
    out["Total_Liabilities"] = q["Total_Liabilities"].fillna(
        q["Liabilities_And_Equity"] - q["Total_Equity"])
    out["EBIT"] = q["Pretax_Income"] + q["Interest_Expense"]          # Yahoo's definition
    out["EBITDA"] = out["EBIT"] + q["Depreciation"]
    out["Working_Capital"] = q["Current_Assets"] - q["Current_Liabilities"]
    long_term = q["Long_Term_Debt"].fillna(q["Long_Term_Debt_Noncurrent"] + q["Debt_Current"])
    out["Total_Debt"] = long_term + q["Short_Term_Borrowings"].fillna(0)
    # EDGAR reports payments as positive amounts; Yahoo (and our data) shows them as outflows.
    out["Capital_Expenditure"] = -q["Capital_Expenditure"]
    out["Dividend_Paid"] = -q["Dividend_Paid"]
    out["Repurchase_Of_Stock"] = -q["Repurchase_Of_Stock"]
    out["Free_Cash_Flow"] = q["Operating_Cash_Flow"] + out["Capital_Expenditure"]

    out = out[COLUMNS].reset_index(names="Date")
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    out.insert(0, "Ticker", ticker)
    return out


def run(tickers: list[str]) -> pd.DataFrame:
    done, failed = download_facts(tickers)
    frames = [extract_quarters(load_facts(ticker), ticker)
              for ticker in tqdm(done, desc="Quarters")]
    quarters = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    output = RAW_DATA_DIR / "financial" / "sec_financial_features.csv"
    quarters.to_csv(output, index=False)
    log.info("SEC EDGAR: %s quarters for %d companies; %d tickers failed%s",
             f"{len(quarters):,}", quarters["Ticker"].nunique(), len(failed),
             f" ({', '.join(failed[:10])})" if failed else "")
    return quarters
