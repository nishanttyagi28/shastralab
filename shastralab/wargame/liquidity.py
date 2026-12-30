"""Square-root liquidity impact, ADV floor and forced-liquidation schedule."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from shastralab import config
from shastralab.pit import snapshot as snapmod
from shastralab.pit.snapshot import Snapshot

MAX_PARTICIPATION = 0.10
ETA = 1.0


@dataclass(frozen=True)
class AdvProfile:
    ticker: str
    adv: float
    floor: float
    tradable: bool
    sigma: float
    spread: float


def adv_from_dollar_volume(
    dollar_volume: pd.Series | np.ndarray, lookback: int = 21
) -> tuple[float, float]:
    """Return (ADV, floor) with floor = 5th percentile of positive finite history."""
    arr = np.asarray(dollar_volume, dtype=float)
    finite = arr[np.isfinite(arr) & (arr > 0.0)]
    floor = float(np.percentile(finite, 5)) if finite.size else 0.0
    recent = arr[-lookback:] if arr.size else np.zeros(0)
    if recent.size == 0:
        return floor, floor
    recent = recent[np.isfinite(recent)]
    mean_recent = float(recent.mean()) if recent.size else 0.0
    if mean_recent <= 0.0:
        return floor, floor
    return max(mean_recent, floor), floor


def _is_index(ticker: str) -> bool:
    return ticker.startswith("^") or ticker in config.INDEX_SERIES


def intraday_range(
    snap: Snapshot, tickers: list[str] | tuple[str, ...], lookback: int | None = 21,
    start: object = None, end: object = None,
) -> dict[str, float]:
    """Median (high-low)/close per ticker from checkpointed bars (spread proxy)."""
    names = [str(t) for t in tickers]
    if not names:
        return {}
    marks = ",".join("?" * len(names))
    sql = f"SELECT ticker, session_date, high, low, close FROM bars WHERE ticker IN ({marks})"
    params: list[object] = list(names)
    if start is not None:
        sql += " AND session_date >= ?"
        params.append(start)
    if end is not None:
        sql += " AND session_date <= ?"
        params.append(end)
    frame = snap.con.execute(sql + " ORDER BY ticker, session_date", params).fetchdf()
    out: dict[str, float] = {}
    for ticker in names:
        sub = frame[frame["ticker"] == ticker]
        if lookback is not None:
            sub = sub.tail(lookback)
        close = sub["close"].astype(float)
        hl = ((sub["high"].astype(float) - sub["low"].astype(float)) / close)
        vals = hl.replace([np.inf, -np.inf], np.nan).dropna()
        out[ticker] = float(vals.median()) if vals.size else 0.0
    return out


def _profile_for_ticker(
    ticker: str, bars: pd.DataFrame, lookback: int, spread: float
) -> AdvProfile:
    ordered = bars.sort_values("session_date")
    close = ordered["close_tr"].astype(float)
    adv, floor = adv_from_dollar_volume(ordered["volume"].astype(float) * close, lookback)
    returns = close.pct_change().dropna()
    sigma = float(returns.tail(lookback).std(ddof=1)) if len(returns) > 1 else 0.0
    if not np.isfinite(sigma):
        sigma = 0.0
    spread = float(spread) if np.isfinite(spread) and spread >= 0.0 else 0.0
    tradable = bool(not _is_index(ticker) and adv > 0.0)
    return AdvProfile(str(ticker), adv, floor, tradable, sigma, spread)


def adv_profiles(
    snap: Snapshot, tickers: list[str] | tuple[str, ...], lookback: int = 21
) -> dict[str, AdvProfile]:
    """Latest ADV, volatility and spread proxies for each ticker from the snapshot."""
    bars = snapmod.bars_tr(snap, list(tickers))
    spreads = intraday_range(snap, tickers, lookback=lookback)
    out: dict[str, AdvProfile] = {}
    for ticker in tickers:
        sub = bars[bars["ticker"] == ticker]
        if sub.empty:
            out[str(ticker)] = AdvProfile(str(ticker), 0.0, 0.0, False, 0.0, 0.0)
            continue
        out[str(ticker)] = _profile_for_ticker(
            str(ticker), sub, lookback, spreads.get(str(ticker), 0.0)
        )
    return out


def impact_cost_rate(
    q_notional: float,
    adv: float,
    sigma: float,
    spread: float,
    eta: float = ETA,
    spread_mult: float = 1.0,
    adv_mult: float = 1.0,
) -> float:
    """Fractional cost of selling q_notional against ADV (square-root impact)."""
    if q_notional <= 0.0:
        return 0.0
    if not np.isfinite(adv) or adv <= 0.0:
        raise ValueError("adv must be positive; apply the ADV floor first")
    participation = q_notional / (adv * max(adv_mult, 1e-12))
    return float(0.5 * spread * spread_mult + eta * sigma * np.sqrt(max(participation, 0.0)))


def liquidation_cost_fraction(
    nav_notional: float | np.ndarray,
    weights: pd.Series,
    profiles: Mapping[str, AdvProfile],
    spread_mult: float = 1.0,
    adv_mult: float = 1.0,
    eta: float = ETA,
    vol_scale: float = 1.0,
) -> float | np.ndarray:
    """Fraction of NAV lost to exit the book; base spread + square-root impact."""
    nav = np.asarray(nav_notional, dtype=float)
    base = 0.0
    coef = 0.0
    for ticker, weight in weights.items():
        profile = profiles.get(str(ticker))
        if profile is None or profile.adv <= 0.0:
            continue
        aw = abs(float(weight))
        if aw == 0.0:
            continue
        base += aw * 0.5 * profile.spread * spread_mult
        scale = eta * profile.sigma * vol_scale
        coef += aw * scale * np.sqrt(aw / (profile.adv * max(adv_mult, 1e-12)))
    cost = base + coef * np.sqrt(np.maximum(nav, 0.0))
    return float(cost) if cost.ndim == 0 else cost


def liquidation_days(
    q_notional: float, adv: float, max_participation: float = MAX_PARTICIPATION
) -> int:
    """Minimum days to exit q_notional at the participation cap."""
    if q_notional <= 0.0:
        return 0
    if adv <= 0.0:
        raise ValueError("adv must be positive")
    return int(np.ceil(q_notional / (max_participation * adv)))


def liquidation_schedule(
    q_notional: float, adv: float, max_participation: float = MAX_PARTICIPATION
) -> list[float]:
    """Slice sizes sold each day under the participation cap."""
    days = liquidation_days(q_notional, adv, max_participation)
    if days == 0:
        return []
    cap = max_participation * adv
    slices = [cap] * (days - 1)
    slices.append(q_notional - cap * (days - 1))
    return slices
