import pandas as pd
import pytest

from src.ingest.market_data import adjust_shares_for_splits


def test_adjust_shares_for_splits_handles_fractional_ratio():
    """Regression test: pandas 3.0 raises TypeError when a fractional split
    ratio is assigned back into an int64-dtype shares Series in place."""
    shares = pd.Series(
        [1000, 1000, 1000],
        index=pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01"]),
        dtype="int64",
    )
    splits = pd.Series([1 / 3], index=pd.to_datetime(["2020-02-15"]))

    adjusted = adjust_shares_for_splits(shares, splits)

    assert adjusted.dtype == "float64"
    assert adjusted.iloc[0] == pytest.approx(1000 / 3)
    assert adjusted.iloc[1] == pytest.approx(1000 / 3)
    assert adjusted.iloc[2] == 1000


def test_adjust_shares_for_splits_only_scales_dates_before_split():
    shares = pd.Series(
        [100, 200],
        index=pd.to_datetime(["2019-01-01", "2021-01-01"]),
        dtype="int64",
    )
    splits = pd.Series([2.0], index=pd.to_datetime(["2020-01-01"]))

    adjusted = adjust_shares_for_splits(shares, splits)

    assert adjusted.iloc[0] == 200
    assert adjusted.iloc[1] == 200
