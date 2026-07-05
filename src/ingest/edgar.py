import json
import requests
import pandas as pd
import os
from dotenv import load_dotenv

load_dotenv()

HEADERS = {"User-Agent": os.getenv("EDGAR_USER_AGENT")}

_ticker_data = None

def _load_ticker_data():
    global _ticker_data
    if _ticker_data is None:
        url = "https://www.sec.gov/files/company_tickers.json"
        _ticker_data = requests.get(url, headers=HEADERS).json()
    return _ticker_data

def get_cik(ticker: str) -> str:
    ticker = ticker.upper()
    data = _load_ticker_data()
    for entry in data.values():
        if entry["ticker"] == ticker:
            return str(entry["cik_str"]).zfill(10)
    raise ValueError(f"Ticker {ticker} not found")

def get_company_facts(cik: str, cache_path: str = None) -> dict:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    facts = requests.get(url, headers=HEADERS).json()
    if cache_path:
        with open(cache_path, "w") as f:
            json.dump(facts, f)
    return facts

def get_sic_code(cik: str) -> dict:
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    data = requests.get(url, headers=HEADERS).json()
    return {"sic": data.get("sic"), "sic_description": data.get("sicDescription")}