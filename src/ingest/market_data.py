import pandas as pd
import yfinance as yf

def normalize_datetime_index(df_or_series):
    obj = df_or_series.copy()
    if obj.index.tz is not None:
        obj.index = obj.index.tz_localize(None)
    return obj.sort_index()

def adjust_shares_for_splits(shares_series: pd.Series, splits: pd.Series) -> pd.Series:
    adjusted = shares_series.astype("float64")
    for split_date, ratio in splits.items():
        mask = adjusted.index < split_date
        adjusted.loc[mask] = adjusted.loc[mask] * ratio
    return adjusted

def get_market_cap(dates: pd.Series, price_df: pd.DataFrame, shares_df: pd.Series) -> list:
    market_caps = []
    for d in dates:
        price_slice = price_df.loc[:d]
        shares_slice = shares_df.loc[:d]
        nearest_price = price_slice["Close"].iloc[-1] if not price_slice.empty else None
        nearest_shares = shares_slice.iloc[-1] if not shares_slice.empty else None
        market_caps.append(nearest_price * nearest_shares if nearest_price and nearest_shares else None)
    return market_caps

def get_price_and_shares(ticker: str, earliest_date) -> tuple:
    t = yf.Ticker(ticker)
    splits = t.splits
    if splits.index.tz is not None:
        splits.index = splits.index.tz_localize(None)

    price_history = normalize_datetime_index(t.history(start=earliest_date.strftime("%Y-%m-%d")))
    price_history = price_history[~price_history.index.duplicated(keep="last")]

    shares_outstanding = normalize_datetime_index(t.get_shares_full(start=earliest_date.strftime("%Y-%m-%d")))
    shares_outstanding = adjust_shares_for_splits(shares_outstanding, splits)
    shares_outstanding = shares_outstanding[~shares_outstanding.index.duplicated(keep="last")]

    return price_history, shares_outstanding