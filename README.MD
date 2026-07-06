# Halal Stock Screener

An automated Shariah-compliance screening tool for public equities, built entirely on free SEC EDGAR filing data. The screener evaluates companies on two axes and layers a trend-prediction model on top of the static rules engine to forecast when a compliance status is likely to flip.

**Live demo:** _link to Streamlit Community Cloud deployment_

---

## Problem Statement

Existing Shariah-compliant stock screeners are largely proprietary, subscription-gated, or provide no visibility into *why* a company passes or fails. This project builds a transparent, reproducible screener using only free data sources (SEC EDGAR, `yfinance`), and goes a step further by predicting whether a company's compliance status is at risk of flipping in the near term — something static screeners don't do.

## What It Screens On

1. **Business activity (hard exclusion)** — SIC code checked against a list of excluded industries (banking, alcohol, gambling, etc.). This is a binary, one-time/annual gate, not something tracked over time like the ratios.
2. **Financial ratios (AAOIFI-style, ~33% thresholds)**
   - `debt_ratio = interest_bearing_debt / market_cap`
   - `interest_income_ratio = (cash + interest_bearing_securities) / market_cap`

A company must clear the SIC filter *and* stay under both ratio thresholds to be labeled compliant.

## Architecture

```
halal-screener/
├── data/
│   ├── raw/              # cached EDGAR + price + news pulls (gitignored)
│   └── processed/        # computed ratios, time series, labels
├── src/
│   ├── ingest/           # EDGAR, price, news pulling
│   ├── features/         # ratio calculation, tag mapping
│   ├── rules/            # SIC exclusion + AAOIFI threshold logic
│   ├── nlp/              # news flagging (optional, post-MVP)
│   ├── model/            # training, evaluation, SHAP
│   └── app/              # Streamlit interface
├── notebooks/            # exploration, EDA
├── models/               # saved model artifacts
├── requirements.txt
└── README.md
```

Finished logic is migrated out of exploratory notebooks into the `src/` package as it's validated — notebooks stay purely for EDA and one-off checks, not production logic.

## Pipeline

1. **Ingestion** — Pull ticker→CIK mapping, company facts (XBRL financials + SIC code) from EDGAR, and price/shares data from `yfinance` to compute market cap. Raw pulls are cached locally to avoid re-hitting EDGAR.
2. **Feature engineering** — Map inconsistent XBRL tag variants to a canonical debt/cash figure per company, align filings to fiscal quarters, compute the two core ratios plus trend features (QoQ % change, rolling volatility).
3. **Rules engine** — Apply the SIC exclusion and ratio thresholds to produce ground-truth compliant/non-compliant labels per company-quarter, and derive the ML target: did the label flip in the *next* quarter?
4. **ML model** — Logistic regression (interpretable baseline) vs. XGBoost/LightGBM (primary), trained on a **time-based split** (train on earlier years, test on later years) to avoid leaking future information. Evaluated on precision/recall/F1 rather than accuracy, since compliance flips are a rare event.
5. **Interpretability** — SHAP values on the XGBoost model to show which feature (rising debt ratio, volatility spike, etc.) drove each prediction.
6. **App** — Streamlit interface: ticker in, PASS/FAIL/BORDERLINE out, with ratio history charted against the 33% threshold line and the model's next-quarter risk forecast.

## Key Technical Decisions

- **Logistic regression vs. XGBoost:** logistic regression is kept as an interpretable baseline; XGBoost is the primary model since the relationship between ratio trends and a compliance flip is expected to be nonlinear.
- **Time-based train/test split, not random shuffling:** random shuffling on time series data leaks future information into training and would overstate performance.
- **Precision/recall/F1 over accuracy:** compliance flips are rare, so a model that always predicts "no flip" would score high on accuracy while being useless.
- **Local training + `joblib` serialization, not Modal/SageMaker:** at this project's scale, a hosted training service is unnecessary overhead — train locally, serialize with `joblib`, deploy the served model with the Streamlit app.

## Known Limitations

- **SIC codes are an imperfect proxy for business activity.** In practice, companies aren't always classified the way you'd expect — e.g., MGM and Las Vegas Sands are filed under `7011` (Hotels) rather than a gambling-specific code, and Altria is filed under `2111` (Cigarettes) rather than the more general `2100`. Any SIC-based exclusion list has to be built and tested against real filings, not assumed from category names.
- **SIC-code screening misses diversified revenue streams** — a company classified as "tech" with a hidden gambling or alcohol subsidiary won't be caught by this layer. This is the motivation for the optional Phase 7 news/NLP layer described below.
- **Ratios can flip purely from stock price movement.** Since market cap is the denominator in both ratios, a falling stock price can push a company out of compliance even though nothing changed on the balance sheet. This is a known quirk of market-cap-denominated Shariah screening, not a bug, and is called out explicitly rather than silently absorbed into the model.
- **XBRL tag reporting is inconsistent across companies.** The tag-mapping function tries multiple known tag variants in priority order and, when several candidates return data, prefers the one with the most reported entries rather than simply the first match — an earlier "first match wins" version was quietly picking sparser, less reliable tags.

## Optional Extension: News/NLP Layer (Phase 7)

Not part of the MVP. The idea is to catch diversified revenue exposure that SIC codes miss, using free sources (Google News RSS, GDELT, EDGAR full-text search of 8-Ks), in increasing order of sophistication: keyword flagging → zero-shot classification (`facebook/bart-large-mnli`) → LLM-based contextual extraction. There's no clean ground truth for this layer, so it would be documented as a qualitative enhancement rather than benchmarked the way the core model is.

## Results

_To be filled in once Phase 4 evaluation is complete: logistic regression vs. XGBoost precision/recall/F1 on the time-based test split._

## Stack

`pandas`, `numpy`, `requests`, `yfinance`, `python-dotenv`, `scikit-learn`, `xgboost`, `shap`, `streamlit`, `joblib`