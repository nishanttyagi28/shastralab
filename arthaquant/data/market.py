from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

from arthaquant.config import (
    ALL_TICKERS,
    LOOKBACK_YEARS,
    PRICE_TTL_HOURS,
    PRICES_PATH,
    RAW_DIR,
    SEED,
    TICKERS,
)

COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]


def _fetch_ticker(ticker: str) -> pd.DataFrame:
    start = date.today() - timedelta(days=365 * LOOKBACK_YEARS)
    df = yf.download(ticker, start=start.isoformat(), auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df = df.rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )
    df["ticker"] = ticker
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df.dropna(subset=["close", "adj_close"])[COLUMNS]


def refresh_prices() -> pd.DataFrame:
    frames = [_fetch_ticker(t) for t in TICKERS]
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PRICES_PATH, index=False)
    return df


def load_prices() -> pd.DataFrame:
    df = pd.read_parquet(PRICES_PATH)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df[COLUMNS]


def synthetic_prices(seed: int = SEED, n_days: int = 260) -> pd.DataFrame:
    """Deterministic fixture for tests only; never used for reported results."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days).date
    frames = []
    for ticker in TICKERS:
        returns = rng.normal(0.0005, 0.015, n_days)
        close = 100.0 * np.cumprod(1.0 + returns)
        spread = rng.uniform(0.002, 0.01, n_days)
        open_ = close * (1.0 + rng.normal(0.0, 0.003, n_days))
        high = np.maximum(open_, close) * (1.0 + spread)
        low = np.minimum(open_, close) * (1.0 - spread)
        volume = rng.integers(100_000, 5_000_000, n_days).astype(float)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": ticker,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "adj_close": close,
                    "volume": volume,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)[COLUMNS]


def fetch_prices(
    tickers: Sequence[str] = ALL_TICKERS, ttl_hours: float = PRICE_TTL_HOURS, force: bool = False
) -> pd.DataFrame:
    raise NotImplementedError


def dollar_volume(prices: pd.DataFrame) -> pd.Series:
    raise NotImplementedError


if __name__ == "__main__":
    prices = refresh_prices()
    counts = prices.groupby("ticker")["date"].agg(["count", "min", "max"])
    print(counts.to_string())
