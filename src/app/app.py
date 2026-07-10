import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.features.model_prep import FEATURES
from src.features.ratios import build_company_dataset
from src.rules.compliance import AAOIFI_THRESHOLD, add_flip_label, label_compliance

MODELS_DIR = PROJECT_ROOT / "models"
BORDERLINE_BAND = 0.04  # from walk-forward validation in notebooks 06/08 - the band width that
                         # empirically best balances precision/recall for "close to the threshold"

st.set_page_config(page_title="Halal Stock Screener", page_icon="\U0001F4C8")


@st.cache_resource
def load_model():
    # Trusted: this .joblib is trained and saved by this same repo's notebooks, not an
    # externally sourced pickle.
    model = joblib.load(MODELS_DIR / "xgboost_model.joblib")
    explainer = shap.TreeExplainer(model)
    return model, explainer


@st.cache_data(ttl=3600, show_spinner=False)
def get_company_history(ticker: str):
    data = build_company_dataset(ticker)
    if data.empty:
        return None
    return add_flip_label(label_compliance(ticker, data))


def classify_status(latest_row) -> tuple[str, str]:
    if latest_row["compliance_status"] == "excluded_business_activity":
        return "EXCLUDED", f"Business activity excluded: {latest_row['sic_description']} (SIC {latest_row['sic_code']})"

    ratio = latest_row["debt_ratio"]
    if abs(ratio - AAOIFI_THRESHOLD) <= BORDERLINE_BAND:
        return "BORDERLINE", f"Debt ratio {ratio:.1%} is within {BORDERLINE_BAND:.0%} of the {AAOIFI_THRESHOLD:.0%} AAOIFI threshold"
    if latest_row["compliance_status"] == "compliant":
        return "PASS", f"Debt ratio {ratio:.1%}, under the {AAOIFI_THRESHOLD:.0%} threshold"
    return "FAIL", f"Debt ratio {ratio:.1%}, over the {AAOIFI_THRESHOLD:.0%} threshold"


def render_ratio_chart(history: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(history["end"], history["debt_ratio"], marker="o", markersize=3, label="Debt ratio")
    ax.axhline(AAOIFI_THRESHOLD, color="firebrick", linestyle="--", linewidth=1, label="33% AAOIFI threshold")
    ax.set_ylabel("Debt ratio")
    ax.set_xlabel("Quarter")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


st.title("Halal Stock Screener")
st.caption("Shariah-compliance screening from live SEC EDGAR filings + AAOIFI debt ratio thresholds.")

ticker_input = st.text_input("Ticker", value="AAPL", max_chars=10).strip().upper()
screen_clicked = st.button("Screen", type="primary")

if screen_clicked and ticker_input:
    with st.spinner(f"Pulling {ticker_input} from SEC EDGAR + Yahoo Finance..."):
        try:
            history = get_company_history(ticker_input)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        except Exception as e:
            st.error(f"Couldn't screen {ticker_input}: {type(e).__name__}: {e}")
            st.stop()

    if history is None:
        st.error(
            f"No debt/cash data found for {ticker_input} -- it may not use the XBRL tags this "
            "screener looks for, or may be a foreign private issuer without a mapped IFRS tag."
        )
        st.stop()

    history["is_currently_non_compliant"] = (history["compliance_status"] == "non_compliant").astype(int)
    latest = history.iloc[-1]
    status, status_detail = classify_status(latest)

    status_color = {"PASS": "green", "BORDERLINE": "orange", "FAIL": "red", "EXCLUDED": "gray"}[status]
    st.markdown(f"## {ticker_input}: :{status_color}[{status}]")
    st.write(status_detail)
    st.caption(f"As of {latest['end'].date()}")

    st.subheader("Debt ratio history")
    st.pyplot(render_ratio_chart(history))

    if status != "EXCLUDED":
        feature_row = latest[FEATURES]
        if feature_row.isna().any() or np.isinf(feature_row.astype(float)).any():
            st.info("Not enough quarterly history yet for a model forecast (need at least 4 tracked quarters).")
        else:
            model, explainer = load_model()
            X = pd.DataFrame([feature_row], columns=FEATURES).astype(float)
            flip_proba = model.predict_proba(X)[0][1]

            st.subheader("Next-quarter compliance-flip risk")
            st.metric("Predicted probability of a status change next quarter", f"{flip_proba:.0%}")

            shap_values = explainer(X)
            st.subheader("Why the model made this call")
            fig, ax = plt.subplots(figsize=(7, 3))
            shap.plots.waterfall(shap_values[0], show=False)
            st.pyplot(plt.gcf())
            plt.close()
elif screen_clicked:
    st.warning("Enter a ticker first.")
