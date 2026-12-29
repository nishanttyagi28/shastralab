from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from arthaquant import config
from arthaquant.config import (
    ALL_TICKERS,
    LOOKBACK_YEARS,
    PRICE_TTL_HOURS,
    PRICES_PATH,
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
    if "Date" in df.columns or "date" in df.columns:
        df = df.reset_index(drop=True)
    else:
        df = df.reset_index()
        if "Date" not in df.columns and "date" not in df.columns:
            df = df.rename(columns={df.columns[0]: "date"})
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


def _read_prices(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df[COLUMNS]


def _cache_fresh(path: Path, tickers: Sequence[str], ttl_hours: float) -> bool:
    if not path.exists():
        return False
    if time.time() - path.stat().st_mtime >= ttl_hours * 3600.0:
        return False
    cached = pd.read_parquet(path, columns=["ticker"])
    return set(tickers) <= set(cached["ticker"].astype(str))


def fetch_prices(
    tickers: Sequence[str] = ALL_TICKERS, ttl_hours: float = PRICE_TTL_HOURS, force: bool = False
) -> pd.DataFrame:
    requested = [str(t) for t in tickers]
    today = datetime.now(UTC).date()
    if not force and _cache_fresh(PRICES_PATH, requested, ttl_hours):
        cached = _read_prices(PRICES_PATH)
        cached = cached[cached["ticker"].isin(requested) & (cached["date"] < today)]
        return cached.reset_index(drop=True)
    if not requested:
        return pd.DataFrame(columns=COLUMNS)
    frames = [_fetch_ticker(t) for t in requested]
    df = pd.concat(frames, ignore_index=True)
    df = df[df["date"] < today]
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)[COLUMNS]
    PRICES_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PRICES_PATH, index=False)
    return df


def refresh_prices() -> pd.DataFrame:  # kept for back-compat
    return fetch_prices(ALL_TICKERS, force=True)


def dollar_volume(prices: pd.DataFrame) -> pd.Series:
    is_crypto = prices["ticker"].map(lambda t: config.asset_class(str(t)) == "crypto")
    values = np.where(
        is_crypto.to_numpy(), prices["volume"].to_numpy(dtype=float),
        prices["volume"].to_numpy(dtype=float) * prices["close"].to_numpy(dtype=float),
    )
    return pd.Series(values, index=prices.index, name="dollar_volume", dtype=float)


def load_prices() -> pd.DataFrame:
    df = _read_prices(PRICES_PATH)
    return df


def synthetic_prices(
    seed: int = SEED, n_days: int = 260, tickers: Sequence[str] = TICKERS
) -> pd.DataFrame:
    """Deterministic fixture for tests only; never used for reported results."""
    chosen = list(tickers)
    rng = np.random.default_rng(seed)
    frames = []
    for ticker in chosen:
        if config.asset_class(str(ticker)) == "crypto":
            dates = pd.date_range("2024-01-01", periods=n_days).date
        else:
            dates = pd.bdate_range("2024-01-01", periods=n_days).date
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


if __name__ == "__main__":
    prices = refresh_prices()
    counts = prices.groupby("ticker")["date"].agg(["count", "min", "max"])
    print(counts.to_string())
