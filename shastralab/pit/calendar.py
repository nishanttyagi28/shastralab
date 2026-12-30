"""Exchange calendars and bi-temporal `known_at` rules, all UTC."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta, tzinfo
from zoneinfo import ZoneInfo

import pandas as pd

from shastralab import config

NSE_INDEX = {"^NSEI", "^INDIAVIX"}
_CRYPTO_SUFFIX = "-USD"
_TZ = {"NSE": ZoneInfo("Asia/Kolkata"), "US": ZoneInfo("America/New_York"), "CRYPTO": UTC}


def require_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware UTC")
    return dt.astimezone(UTC)


def market_of(ticker: str) -> str:
    if ticker.endswith(_CRYPTO_SUFFIX) or ticker.endswith("USDT"):
        return "CRYPTO"
    if ticker.endswith(".NS") or ticker in NSE_INDEX:
        return "NSE"
    return "US"


def market_tz(ticker: str) -> tzinfo:
    return _TZ[market_of(ticker)]


def _local(day: date, hhmm: tuple[int, int], market: str) -> datetime:
    hour, minute = hhmm
    return datetime.combine(day, time(hour, minute), tzinfo=_TZ[market]).astimezone(UTC)


def session_open(ticker: str, session_date: date) -> datetime:
    market = market_of(ticker)
    if market == "CRYPTO":
        return datetime.combine(session_date, time(0, 0), tzinfo=UTC)
    return _local(session_date, config.SESSION_OPEN[market], market)


def session_close(ticker: str, session_date: date) -> datetime:
    market = market_of(ticker)
    if market == "CRYPTO":
        raise ValueError("crypto bars use kline closeTime, not exchange session close")
    return _local(session_date, config.SESSION_CLOSE[market], market)


def known_at_for_bar(ticker: str, event_time: datetime) -> datetime:
    event_time = require_utc(event_time)
    lag = timedelta(minutes=1) if market_of(ticker) == "CRYPTO" else timedelta(minutes=15)
    return event_time + lag


def known_at_for_action(ticker: str, ex_date: date) -> datetime:
    market = market_of(ticker)
    tz = _TZ["CRYPTO" if market == "CRYPTO" else market]
    return datetime.combine(ex_date, time(0, 0), tzinfo=tz).astimezone(UTC)


def execution_timing_ok(bars: pd.DataFrame) -> tuple[bool, str | None]:
    """Every next-session exchange open must be strictly after the prior bar's known_at."""
    ordered = bars.copy()
    if pd.api.types.is_datetime64_any_dtype(ordered["session_date"]):
        ordered["session_date"] = ordered["session_date"].dt.date
    else:
        ordered["session_date"] = [pd.Timestamp(v).date() for v in ordered["session_date"]]
    ordered = ordered.sort_values(["ticker", "session_date"])
    for ticker, group in ordered.groupby("ticker", sort=False):
        if market_of(str(ticker)) == "CRYPTO":
            continue
        known, opens = list(group["known_at"]), list(group["open_known_at"])
        days = list(group["session_date"])
        for i in range(1, len(group)):
            if pd.Timestamp(opens[i]) <= pd.Timestamp(known[i - 1]):
                return False, f"{ticker}@{days[i].isoformat()}"
    return True, None


def next_session_open(ticker: str, after: datetime) -> datetime:
    after = require_utc(after)
    market = market_of(ticker)
    if market == "CRYPTO":
        candidate = datetime.combine(after.date(), time(0, 0), tzinfo=UTC)
        return candidate if candidate > after else candidate + timedelta(days=1)
    tz = _TZ[market]
    day = after.astimezone(tz).date()
    for _ in range(14):
        if day.weekday() < 5:
            candidate = _local(day, config.SESSION_OPEN[market], market)
            if candidate > after:
                return candidate
        day += timedelta(days=1)
    raise ValueError("no session open found within 14 days")
