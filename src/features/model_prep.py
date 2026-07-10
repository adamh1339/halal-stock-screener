import numpy as np
import pandas as pd

FEATURES = [
    "debt_ratio",
    "debt_ratio_qoq_change",
    "debt_ratio_rolling_vol",
    "is_currently_non_compliant",
]
TARGET = "status_flipped"


def prepare_model_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Filter and feature-engineer the persisted compliance panel for modeling.

    Shared by every model notebook so the baseline and any model compared
    against it are trained/evaluated on the exact same population.

    - Drops excluded_business_activity rows: their status is a static SIC-code
      gate, not ratio-driven, so `status_flipped` is trivially always False
      for them regardless of the ratio features.
    - Adds `is_currently_non_compliant`, the company's *current* regime. Without
      this, "flip" conflates breaching compliance (rising debt_ratio, currently
      compliant) with recovering it (falling debt_ratio, currently non-compliant)
      into one undifferentiated label -- two opposite events with opposite
      relationships to debt_ratio_qoq_change. Note this has to be the current
      status as a separate categorical, not a shifted/rescaled version of
      debt_ratio: an earlier attempt used `debt_ratio - AAOIFI_THRESHOLD`, but
      that's an affine transform of a feature already in the model -- it adds
      no information a linear model's intercept doesn't already have, and no
      split a tree can't already make directly on debt_ratio.
    - Drops rows missing qoq_change/rolling_vol (a company's first 1-3
      tracked quarters, before there's enough history) rather than filling
      with 0, and drops the rare inf rows pct_change() produces when the
      prior debt_ratio was ~0.
    """
    df = panel[panel["compliance_status"] != "excluded_business_activity"].copy()
    df["is_currently_non_compliant"] = (df["compliance_status"] == "non_compliant").astype(int)

    df = df.dropna(subset=FEATURES)
    inf_mask = np.isinf(df[FEATURES]).any(axis=1)
    df = df[~inf_mask]

    return df.reset_index(drop=True)


def time_based_split(df: pd.DataFrame, date_col: str = "end", quantile: float = 0.8):
    """Split on a date cutoff (not randomly) to avoid leaking later-period
    information into training."""
    cutoff_date = df[date_col].quantile(quantile)
    train_df = df[df[date_col] <= cutoff_date]
    test_df = df[df[date_col] > cutoff_date]
    return train_df, test_df, cutoff_date


REGRESSION_FEATURES = [
    "debt_ratio",
    "debt_ratio_qoq_change",
    "debt_ratio_rolling_vol",
    "market_cap_qoq_change",
]
REGRESSION_TARGET = "debt_ratio_next"


def prepare_regression_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Filter and feature-engineer the persisted compliance panel for the
    ratio-level regression target (predict next quarter's actual debt_ratio,
    not a binarized flip label).

    - Drops excluded_business_activity rows: the SIC gate overrides the ratio
      check for them regardless of what debt_ratio does, so their trajectory
      isn't relevant to the compliance-conclusion use case this feeds into.
    - Target is `debt_ratio` shifted -1 *within each ticker*, sorted by `end`
      -- next quarter's actual ratio, not a change/delta. A company's last
      tracked quarter has no "next" value, so it's dropped (NaN target).
    - `is_currently_non_compliant` is intentionally excluded from
      REGRESSION_FEATURES: it's a coarse binary derived from the very
      quantity (debt_ratio) already in the feature set at full precision --
      redundant here the same way debt_ratio - AAOIFI_THRESHOLD was for the
      classifier.
    - Same inf/NaN handling as prepare_model_frame: drop rather than fill,
      since there's no principled fabricated value for "not enough history"
      or "prior debt_ratio was ~0".
    """
    df = panel[panel["compliance_status"] != "excluded_business_activity"].copy()
    df = df.sort_values(["ticker", "end"])
    df[REGRESSION_TARGET] = df.groupby("ticker")["debt_ratio"].shift(-1)

    cols = REGRESSION_FEATURES + [REGRESSION_TARGET]
    df = df.dropna(subset=cols)
    inf_mask = np.isinf(df[cols]).any(axis=1)
    df = df[~inf_mask]

    return df.reset_index(drop=True)
