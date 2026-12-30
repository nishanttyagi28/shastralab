"""Information-clock alignment on exchange close `known_at`, never naive calendar dates."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from shastralab.pit import calendar as cal
from shastralab.pit import snapshot as snapmod
from shastralab.pit.snapshot import Snapshot


def returns_panel(bars: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker daily returns from bars, masking calendar gaps > 7 days."""
    parts: dict[str, pd.Series] = {}
    for ticker, group in bars.groupby("ticker"):
        ordered = group.sort_values("session_date")
        dates = pd.to_datetime(ordered["session_date"])
        ret = ordered["close_tr"].astype(float).pct_change().mask(dates.diff().dt.days > 7)
        parts[str(ticker)] = pd.Series(ret.to_numpy(), index=dates)
    return pd.DataFrame(parts).sort_index()


def _ticker_returns(bars: pd.DataFrame, ticker: str) -> pd.Series:
    group = bars[bars["ticker"] == ticker].copy()
    if group.empty:
        return pd.Series(dtype=float)
    group["known_ts"] = pd.to_datetime(group["known_at"], utc=True)
    group = group.sort_values("known_ts")
    returns = group["close_tr"].astype(float).pct_change()
    gap = pd.to_datetime(group["session_date"]).diff().dt.days > 7
    returns = returns.mask(gap)
    mask = returns.notna()
    series = pd.Series(
        returns[mask].to_numpy(dtype=float),
        index=pd.DatetimeIndex(group.loc[mask, "known_ts"]),
        name=ticker,
    )
    return series[~series.index.duplicated(keep="last")]


def _grid_index(
    pieces: dict[str, pd.Series], tickers: Sequence[str]
) -> pd.DatetimeIndex:
    non_crypto = [t for t in tickers if cal.market_of(str(t)) != "CRYPTO"]
    sources = [t for t in (non_crypto or list(tickers))]
    stamps: set[pd.Timestamp] = set()
    for ticker in sources:
        series = pieces.get(str(ticker))
        if series is not None and not series.empty:
            stamps.update(pd.Timestamp(ts) for ts in series.index)
    if not stamps:
        return pd.DatetimeIndex([], name="close_utc", tz="UTC")
    return pd.DatetimeIndex(sorted(stamps), name="close_utc")


def info_clock_returns(snap: Snapshot, tickers: Sequence[str]) -> pd.DataFrame:
    """As-of returns sampled on the information clock of exchange closes.

    Index: known_at timestamps named close_utc. A return enters the frame only at its
    `known_at`, so a US close on day d is used by NSE on the next session, not day d.
    """
    names = [str(t) for t in tickers]
    if not names:
        return pd.DataFrame(columns=[])
    bars = snapmod.bars_tr(snap, names)
    pieces = {ticker: _ticker_returns(bars, ticker) for ticker in names}
    grid = _grid_index(pieces, names)
    if grid.empty:
        return pd.DataFrame(columns=names, index=grid, dtype=float)
    columns: dict[str, pd.Series] = {}
    for ticker in names:
        series = pieces[ticker]
        if series.empty:
            columns[ticker] = pd.Series(index=grid, dtype=float)
            continue
        reindexed = series.reindex(grid, method="ffill")
        columns[ticker] = pd.Series(reindexed.to_numpy(dtype=float), index=grid, name=ticker)
    frame = pd.DataFrame(columns, index=grid)
    frame.index = grid
    return frame.dropna(how="all")


def session_returns(snap: Snapshot, ticker: str) -> pd.Series:
    """Simple returns indexed by session_date for one ticker (convenience helper)."""
    bars = snapmod.bars_tr(snap, [ticker])
    group = bars[bars["ticker"] == ticker].sort_values("session_date")
    values = group["close_tr"].astype(float).pct_change().to_numpy()
    index = pd.Index(group["session_date"], name="session_date")
    return pd.Series(values, index=index, name=ticker)
