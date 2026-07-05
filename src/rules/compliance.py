import requests
import pandas as pd
from src.ingest.edgar import HEADERS, get_cik

AAOIFI_THRESHOLD = 0.33

EXCLUDED_SIC_CODES = {
    "6020": "Banking",
    "6021": "National Commercial Banks",
    "6022": "State Commercial Banks",
    "6199": "Finance Services",
    "6311": "Life Insurance",
    "6331": "Fire, Marine & Casualty Insurance",
    "6411": "Insurance Agents, Brokers & Service",
    "7993": "Services-Amusement & Recreation (Gambling-adjacent)",
    "2080": "Beverages (may include non-alcoholic — flagged for manual review)",
    "2100": "Tobacco Products",
}


def get_sic_code(cik: str) -> dict:
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    data = requests.get(url, headers=HEADERS).json()
    return {"sic": data.get("sic"), "sic_description": data.get("sicDescription")}


def is_business_excluded(sic_code: str) -> bool:
    return sic_code in EXCLUDED_SIC_CODES


def check_ratio_compliance(row) -> str:
    if row["debt_ratio"] > AAOIFI_THRESHOLD:
        return "non_compliant"
    return "compliant"


def label_compliance(ticker: str, merged_df: pd.DataFrame) -> pd.DataFrame:
    cik = get_cik(ticker)
    sic_info = get_sic_code(cik)

    df = merged_df.copy()

    if is_business_excluded(sic_info["sic"]):
        df["compliance_status"] = "excluded_business_activity"
    else:
        df["compliance_status"] = df.apply(check_ratio_compliance, axis=1)

    df["sic_code"] = sic_info["sic"]
    df["sic_description"] = sic_info["sic_description"]
    return df


def add_flip_label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("end").reset_index(drop=True)
    df["next_status"] = df["compliance_status"].shift(-1)
    df["status_flipped"] = (df["compliance_status"] != df["next_status"]) & df["next_status"].notna()
    return df