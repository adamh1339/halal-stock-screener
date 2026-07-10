from pathlib import Path
import pandas as pd
from src.ingest.edgar import get_cik, get_company_facts
from src.ingest.market_data import get_price_and_shares, get_market_cap

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "raw"

DEBT_TAGS = ["LongTermDebtNoncurrent", "LongTermDebt", "DebtCurrent", "LongTermDebtAndCapitalLeaseObligations", "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities", "LongTermDebtCurrent", "DebtInstrumentCarryingAmount"]
CASH_TAGS = ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash"]

# Foreign private issuers (20-F filers) report under IFRS, not us-gaap, with different tag names.
IFRS_DEBT_TAGS = ["Borrowings", "NoncurrentBorrowings", "ShorttermBorrowings"]
IFRS_CASH_TAGS = ["CashAndCashEquivalents", "Cash"]

FILING_FORMS = ["10-Q", "10-K", "20-F", "20-F/A", "6-K"]

def get_tag_value(facts: dict, tag_candidates: list, unit="USD", taxonomy="us-gaap") -> pd.DataFrame:
    taxonomy_facts = facts["facts"].get(taxonomy, {})
    best_df = pd.DataFrame()
    for tag in tag_candidates:
        if tag in taxonomy_facts and unit in taxonomy_facts[tag]["units"]:
            df = pd.DataFrame(taxonomy_facts[tag]["units"][unit])
            df["tag_used"] = tag
            if len(df) > len(best_df):
                best_df = df
    return best_df

def clean_quarterly(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df[df["form"].isin(FILING_FORMS)].copy()
    df["end"] = pd.to_datetime(df["end"])
    df["filed"] = pd.to_datetime(df["filed"])
    df = df.sort_values(["end", "filed"]).drop_duplicates(subset="end", keep="last")
    return df[["end", "val"]].reset_index(drop=True)

def build_company_dataset(ticker: str) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cik = get_cik(ticker)
    facts = get_company_facts(cik, cache_path=str(CACHE_DIR / f"{ticker.lower()}_facts.json"))

    df_debt = get_tag_value(facts, DEBT_TAGS)
    df_cash = get_tag_value(facts, CASH_TAGS)

    if df_debt.empty and df_cash.empty:
        df_debt = get_tag_value(facts, IFRS_DEBT_TAGS, taxonomy="ifrs-full")
        df_cash = get_tag_value(facts, IFRS_CASH_TAGS, taxonomy="ifrs-full")

    if df_debt.empty or df_cash.empty:
        print(f"WARNING: missing debt or cash data for {ticker}")
        return pd.DataFrame()

    debt_clean = clean_quarterly(df_debt)
    cash_clean = clean_quarterly(df_cash)

    earliest_date = debt_clean["end"].min() - pd.Timedelta(days=30)
    price_history, shares_outstanding = get_price_and_shares(ticker, earliest_date)

    debt_clean["market_cap"] = get_market_cap(debt_clean["end"], price_history, shares_outstanding)

    merged = debt_clean.merge(cash_clean, on="end", suffixes=("_debt", "_cash"))
    merged["debt_ratio"] = merged["val_debt"] / merged["market_cap"]
    merged = merged.dropna(subset=["market_cap"]).reset_index(drop=True)

    merged = merged.sort_values("end").reset_index(drop=True)
    merged["debt_ratio_qoq_change"] = merged["debt_ratio"].pct_change()
    merged["debt_ratio_rolling_vol"] = merged["debt_ratio"].rolling(4).std()
    merged["market_cap_qoq_change"] = merged["market_cap"].pct_change()

    merged["ticker"] = ticker
    return merged