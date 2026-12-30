"""Macro and index data plus explicitly-derived volatility/basis proxies.

Live series come from Yahoo Finance and are cached to parquet. When offline and no cache is
present, only honest local-price-derived proxies are returned (labelled via ``source``); we
never fabricate options-implied volatility.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from shastralab.config import PRICES_PATH, RAW_DIR

EXPANDED_NSE_TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "BHARTIARTL.NS",
    "LT.NS",
]
INDEX_TICKERS = {"nifty50": "^NSEI", "nifty_midcap": "^NSEMDCP50", "india_vix": "^INDIAVIX"}
MACRO_TICKERS = {"us10y": "^TNX", "dxy": "DX-Y.NYB", "crude": "CL=F"}
ALL_SERIES = {**INDEX_TICKERS, **MACRO_TICKERS}
MACRO_COLUMNS = ["date", "series", "value", "source"]
MACRO_CACHE_PATH = RAW_DIR / "macro_indices.parquet"


def _filter_dates(
    df: pd.DataFrame, start: str | date | None, end: str | date | None
) -> pd.DataFrame:
    if df.empty or (start is None and end is None):
        return df.reset_index(drop=True)
    dates = pd.to_datetime(df["date"])
    mask = pd.Series(True, index=df.index)
    if start is not None:
        mask &= dates >= pd.Timestamp(start)
    if end is not None:
        mask &= dates <= pd.Timestamp(end)
    return df.loc[mask].reset_index(drop=True)


def _fetch_series(
    series: str, symbol: str, start: str | None, end: str | None
) -> pd.DataFrame:
    df = yf.download(symbol, start=start, end=end, auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError(f"empty yfinance response for {symbol}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return pd.DataFrame(
        {
            "date": pd.to_datetime(close.index).date,
            "series": series,
            "value": close.to_numpy(dtype=float),
            "source": "live",
        }
    ).dropna(subset=["value"]).reset_index(drop=True)


def _derive_from_local_prices(
    start: str | date | None, end: str | date | None
) -> pd.DataFrame:
    if not PRICES_PATH.exists():
        return pd.DataFrame(columns=MACRO_COLUMNS)
    prices = pd.read_parquet(PRICES_PATH)
    prices["date"] = pd.to_datetime(prices["date"])
    pivot = prices.pivot_table(index="date", columns="ticker", values="adj_close", aggfunc="last")
    pivot = pivot.sort_index()
    returns = pivot / pivot.shift(1) - 1.0
    composite = (1.0 + returns.mean(axis=1).fillna(0.0)).cumprod() * 100.0
    realized = returns.mean(axis=1).rolling(21, min_periods=10).std() * np.sqrt(252) * 100.0
    frames = [
        pd.DataFrame(
            {
                "date": composite.index.date,
                "series": "equity_proxy",
                "value": composite.to_numpy(dtype=float),
                "source": "derived_from_local_prices",
            }
        ),
        pd.DataFrame(
            {
                "date": realized.index.date,
                "series": "realized_vol_proxy",
                "value": realized.to_numpy(dtype=float),
                "source": "derived_from_local_prices",
            }
        ),
    ]
    out = pd.concat(frames, ignore_index=True).dropna(subset=["value"])
    return _filter_dates(out[MACRO_COLUMNS], start, end)


def load_macro_and_indices(
    cache_path: str | Path = MACRO_CACHE_PATH,
    start: str | date | None = None,
    end: str | date | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load macro/index series (long: date, series, value, source) with offline fallbacks."""
    cache = Path(cache_path)
    if cache.exists() and not refresh:
        cached = _filter_dates(pd.read_parquet(cache), start, end)
        if not cached.empty:
            return cached
    start_s = start.isoformat() if isinstance(start, date) else start
    end_s = end.isoformat() if isinstance(end, date) else end
    try:
        frames = [
            _fetch_series(series, symbol, start_s, end_s)
            for series, symbol in ALL_SERIES.items()
        ]
        live = pd.concat(frames, ignore_index=True)[MACRO_COLUMNS]
        if refresh or not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            live.to_parquet(cache, index=False)
        return _filter_dates(live, start, end)
    except Exception:
        if cache.exists():
            cached = _filter_dates(pd.read_parquet(cache), start, end)
            if not cached.empty:
                return cached
        return _derive_from_local_prices(start, end)


def macro_to_wide(macro_df: pd.DataFrame | None) -> pd.DataFrame:
    """Pivot long macro frame to date-indexed wide frame, forward-filled."""
    if macro_df is None or macro_df.empty:
        return pd.DataFrame()
    if "series" not in macro_df.columns:
        wide = macro_df.copy()
        if "date" in wide.columns:
            wide["date"] = pd.to_datetime(wide["date"])
            wide = wide.set_index("date")
        wide.index = pd.to_datetime(wide.index)
        return wide.sort_index().ffill()
    wide = macro_df.pivot_table(index="date", columns="series", values="value", aggfunc="last")
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index().ffill()


def compute_vol_skew_and_basis_proxies(
    prices_df: pd.DataFrame, macro_df: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Derived per-ticker volatility/carry proxies; never uses or invents options IV.

    ``vol_skew_21d`` = 21d downside realized vol - upside realized vol (annualized).
    ``vix_realized_spread`` = India VIX level - 21d annualized realized vol in vol points,
    NaN with ``vix_proxy_available=False`` when no live/cached India VIX series exists.
    ``carry_proxy_21d`` = 5d minus 21d price momentum (short-vs-medium carry proxy, derived).
    """
    wide = macro_to_wide(macro_df)
    has_vix = "india_vix" in wide.columns and bool(wide["india_vix"].notna().any())
    vix = wide["india_vix"].dropna() if has_vix else pd.Series(dtype=float)
    vix_right = pd.DataFrame(
        {"_ts": pd.to_datetime(vix.index), "india_vix": vix.to_numpy(dtype=float)}
    ).sort_values("_ts")
    frames: list[pd.DataFrame] = []
    for ticker, g in prices_df.groupby("ticker", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        price_col = "adj_close" if "adj_close" in g.columns else "close"
        price = g[price_col].astype(float)
        logret = np.log(price).diff()
        down_vol = (
            np.sqrt((logret.clip(upper=0.0) ** 2).rolling(21, min_periods=10).mean())
            * np.sqrt(252)
        )
        up_vol = (
            np.sqrt((logret.clip(lower=0.0) ** 2).rolling(21, min_periods=10).mean())
            * np.sqrt(252)
        )
        realized = logret.rolling(21, min_periods=10).std() * np.sqrt(252)
        short_mom = price / price.shift(5) - 1.0
        medium_mom = price / price.shift(21) - 1.0
        out = pd.DataFrame(
            {
                "date": g["date"],
                "ticker": ticker,
                "downside_vol_21d": down_vol,
                "upside_vol_21d": up_vol,
                "vol_skew_21d": down_vol - up_vol,
                "realized_vol_21d": realized,
                "carry_proxy_21d": short_mom - medium_mom,
                "carry_is_derived": True,
                "vix_proxy_available": has_vix,
            }
        )
        if has_vix:
            left = pd.DataFrame({"_ts": pd.to_datetime(g["date"])})
            merged = pd.merge_asof(left, vix_right, on="_ts", direction="backward")
            out["india_vix"] = merged["india_vix"].to_numpy(dtype=float)
            out["vix_realized_spread"] = out["india_vix"] - realized * 100.0
        else:
            out["india_vix"] = np.nan
            out["vix_realized_spread"] = np.nan
        frames.append(out)
    if not frames:
        return pd.DataFrame(
            columns=[
                "date",
                "ticker",
                "downside_vol_21d",
                "upside_vol_21d",
                "vol_skew_21d",
                "realized_vol_21d",
                "carry_proxy_21d",
                "carry_is_derived",
                "vix_proxy_available",
                "india_vix",
                "vix_realized_spread",
            ]
        )
    return pd.concat(frames, ignore_index=True)
