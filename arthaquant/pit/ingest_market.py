"""Market bars and corporate actions -> pit_bars / pit_actions."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from arthaquant.pit import calendar as cal
from arthaquant.pit import store

Fetch = Callable[[str], bytes]
CRYPTO_SYMBOLS = {"BTCUSDT": "BTC-USD", "ETHUSDT": "ETH-USD"}
YF_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    "?period1={start}&period2={end}&interval=1d&events=div%2Csplit"
)
BINANCE_URL = (
    "https://api.binance.com/api/v3/klines?symbol={symbol}"
    "&interval=1d&startTime={start}&endTime={end}&limit=1000"
)


def _as_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.Timestamp(value).date()


def _as_utc(value: object) -> datetime:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        raise ValueError(f"naive timestamp in fixture: {value!r}")
    return ts.tz_convert("UTC").to_pydatetime()


def _bar_rows(raw: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for r in raw.itertuples(index=False):
        ticker = str(r.ticker)
        if cal.market_of(ticker) == "CRYPTO":
            continue  # crypto bars come from Binance klines
        day = _as_date(r.session_date)
        event = cal.session_close(ticker, day)
        rows.append(
            {
                "ticker": ticker,
                "session_date": day,
                "event_time": event,
                "known_at": cal.known_at_for_bar(ticker, event),
                "open": float(r.open),
                "high": float(r.high),
                "low": float(r.low),
                "close": float(r.close),
                "volume": float(r.volume),
                "open_known_at": cal.session_open(ticker, day),
                "source": str(r.source),
                "pit_quality": "exact",
            }
        )
    return rows


def _binance_rows(klines: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for r in klines.itertuples(index=False):
        ticker = CRYPTO_SYMBOLS.get(str(r.symbol))
        if ticker is None:
            continue
        open_time = _as_utc(r.open_time)
        close_time = _as_utc(r.close_time)
        rows.append(
            {
                "ticker": ticker,
                "session_date": open_time.date(),
                "event_time": close_time,
                "known_at": cal.known_at_for_bar(ticker, close_time),
                "open": float(r.open),
                "high": float(r.high),
                "low": float(r.low),
                "close": float(r.close),
                "volume": float(r.volume),
                "open_known_at": open_time,
                "source": str(r.source),
                "pit_quality": "exact",
            }
        )
    return rows


def _action_rows(actions: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for r in actions.itertuples(index=False):
        ticker = str(r.ticker)
        ex_date = _as_date(r.ex_date)
        rows.append(
            {
                "ticker": ticker,
                "ex_date": ex_date,
                "kind": str(r.kind),
                "value": float(r.value),
                "known_at": cal.known_at_for_action(ticker, ex_date),
                "source": str(r.source),
                "pit_quality": "lagged_proxy",
            }
        )
    return rows


def ingest_market_fixtures(
    fixture_dir: Path, pit_path: Path | None = None
) -> dict[str, int]:
    fixture_dir = Path(fixture_dir)
    bars_raw = pd.concat(
        [
            pd.read_parquet(fixture_dir / "market_bars.parquet"),
            pd.read_parquet(fixture_dir / "index_2008.parquet"),
        ],
        ignore_index=True,
    )
    klines = pd.read_parquet(fixture_dir / "binance_klines.parquet")
    actions = pd.read_parquet(fixture_dir / "corp_actions.parquet")
    bars = pd.DataFrame(_bar_rows(bars_raw) + _binance_rows(klines))
    action_rows = pd.DataFrame(_action_rows(actions))
    store.append_rows("pit_bars", bars, "fixtures:market", pit_path)
    store.append_rows("pit_actions", action_rows, "fixtures:actions", pit_path)
    return {"pit_bars": len(bars), "pit_actions": len(action_rows)}


def _chart_frame(payload: bytes, ticker: str) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    chart = json.loads(payload.decode("utf-8"))["chart"]["result"][0]
    result_times = chart.get("timestamp", [])
    quote = chart["indicators"]["quote"][0]
    tz = cal.market_tz(ticker)
    rows: list[dict[str, object]] = []
    for i, ts in enumerate(result_times):
        day = pd.Timestamp(ts, unit="s", tz="UTC").tz_convert(tz).date()
        rows.append(
            {
                "ticker": ticker,
                "session_date": day,
                "open": quote["open"][i],
                "high": quote["high"][i],
                "low": quote["low"][i],
                "close": quote["close"][i],
                "volume": quote["volume"][i],
                "source": "yfinance",
            }
        )
    events = chart.get("events", {})
    acts: list[dict[str, object]] = []
    for kind, key in (("split", "splits"), ("dividend", "dividends")):
        for ev in events.get(key, {}).values():
            day = pd.Timestamp(ev["date"], unit="s", tz="UTC").tz_convert(tz).date()
            value = ev.get("splitRatio") if kind == "split" else ev.get("amount")
            if value is not None and float(value) > 0:
                acts.append(
                    {"ticker": ticker, "ex_date": day, "kind": kind, "value": float(value),
                     "source": "yfinance"}
                )
    bars = pd.DataFrame(rows)
    return bars, acts


def fetch_yfinance_bars(
    ticker: str, start: date, end: date, fetch: Fetch
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    start_ts = int(datetime(start.year, start.month, start.day, tzinfo=UTC).timestamp())
    end_ts = int(datetime(end.year, end.month, end.day, tzinfo=UTC).timestamp())
    url = YF_URL.format(ticker=ticker, start=start_ts, end=end_ts)
    return _chart_frame(fetch(url), ticker)


def fetch_binance_klines(
    symbol: str, start: date, end: date, fetch: Fetch
) -> pd.DataFrame:
    start_ms = int(datetime(start.year, start.month, start.day, tzinfo=UTC).timestamp() * 1000)
    end_ms = int(datetime(end.year, end.month, end.day, tzinfo=UTC).timestamp() * 1000) - 1
    url = BINANCE_URL.format(symbol=symbol, start=start_ms, end=end_ms)
    raw = json.loads(fetch(url).decode("utf-8"))
    cols = ("open", "high", "low", "close", "volume")
    return pd.DataFrame(
        [
            {
                "symbol": symbol,
                "source": "binance",
                "open_time": pd.Timestamp(b[0], unit="ms", tz="UTC"),
                "close_time": pd.Timestamp(b[6], unit="ms", tz="UTC"),
                **{c: float(b[i]) for i, c in enumerate(cols, 1)},
            }
            for b in raw
        ]
    )


def ingest_market_online(
    tickers: list[str], start: date, end: date, fetch: Fetch, pit_path: Path | None = None
) -> dict[str, int]:
    bars: list[pd.DataFrame] = []
    actions: list[dict[str, object]] = []
    klines: list[pd.DataFrame] = []
    for ticker in tickers:
        if cal.market_of(ticker) == "CRYPTO":
            symbol = next((k for k, v in CRYPTO_SYMBOLS.items() if v == ticker), None)
            if symbol:
                klines.append(fetch_binance_klines(symbol, start, end, fetch))
        else:
            frame, acts = fetch_yfinance_bars(ticker, start, end, fetch)
            if not frame.empty:
                bars.append(frame)
            actions.extend(acts)
    raw = pd.concat(bars, ignore_index=True) if bars else pd.DataFrame(
        columns=["ticker", "session_date", "open", "high", "low", "close", "volume", "source"]
    )
    binance = pd.concat(klines, ignore_index=True) if klines else pd.DataFrame(
        columns=["symbol", "source", "open_time", "close_time", "open", "high", "low",
                 "close", "volume"]
    )
    bars_df = pd.DataFrame(_bar_rows(raw) + _binance_rows(binance))
    acts_df = pd.DataFrame(_action_rows(pd.DataFrame(actions)))
    if not bars_df.empty:
        store.append_rows("pit_bars", bars_df, "online:market", pit_path)
    if not acts_df.empty:
        store.append_rows("pit_actions", acts_df, "online:actions", pit_path)
    return {"pit_bars": len(bars_df), "pit_actions": len(acts_df)}
