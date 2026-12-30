"""Frozen, in-memory point-in-time snapshots. The only module that reads data/pit.duckdb."""
from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pandas as pd

from arthaquant import config
from arthaquant.data.feature_store import _frame_hash
from arthaquant.hashing import canonical_json
from arthaquant.pit import calendar as cal
from arthaquant.schemas import FilingChunk

if TYPE_CHECKING:
    from arthaquant.rag.hybrid import HybridRetriever

SNAP_TABLES = (
    "bars", "actions", "fund", "macro", "macro_vintages", "docs", "universe", "artifacts"
)
_QUALITY_TABLES = ("bars", "actions", "fund", "macro", "docs")
_BAR_COLS = ["ticker", "session_date", "known_at", "open_known_at",
             "open", "close", "close_tr", "volume"]


@dataclass(frozen=True)
class Snapshot:
    as_of: datetime
    con: duckdb.DuckDBPyConnection
    hash: str
    quality_mix: dict[str, float]


def _latest(table: str, key: str, ts: str) -> str:
    return (
        f"CREATE TABLE {table} AS SELECT * FROM raw.pit_{table} WHERE known_at <= {ts} "
        f"QUALIFY row_number() OVER (PARTITION BY {key} ORDER BY known_at DESC) = 1"
    )


def _create_tables(con: duckdb.DuckDBPyConnection, as_of: datetime) -> None:
    stamp = cal.require_utc(as_of).strftime("%Y-%m-%d %H:%M:%S.%f+00:00")
    ts = f"TIMESTAMPTZ '{stamp}'"
    ddl = [
        _latest("bars", "ticker, event_time", ts),
        _latest("actions", "ticker, ex_date, kind", ts),
        f"CREATE TABLE fund AS SELECT * FROM raw.pit_fund WHERE known_at <= {ts}",
        _latest("macro", "series, obs_date", ts),
        f"CREATE TABLE macro_vintages AS SELECT * FROM raw.pit_macro WHERE known_at <= {ts}",
        _latest("docs", "chunk_id", ts),
        f"CREATE TABLE universe AS SELECT * FROM raw.pit_universe WHERE added_known_at <= {ts}",
        _latest("artifacts", "artifact_id", ts),
    ]
    for stmt in ddl:
        con.execute(stmt)


def snapshot_hash(con: duckdb.DuckDBPyConnection) -> str:
    per_table = {}
    for table in SNAP_TABLES:
        frame = con.execute(f"SELECT * FROM {table}").fetchdf()
        per_table[table] = _frame_hash(frame)
    return hashlib.sha256(canonical_json(per_table).encode("utf-8")).hexdigest()


def _quality_mix(con: duckdb.DuckDBPyConnection) -> dict[str, float]:
    counts: dict[str, int] = defaultdict(int)
    total = 0
    for table in _QUALITY_TABLES:
        rows = con.execute(f"SELECT pit_quality, COUNT(*) FROM {table} GROUP BY 1").fetchall()
        for quality, n in rows:
            counts[str(quality)] += int(n)
            total += int(n)
    return {k: counts[k] / total for k in sorted(counts)} if total else {}


def _materialize(as_of: datetime, pit_path: Path) -> Snapshot:
    as_of = cal.require_utc(as_of)
    con = duckdb.connect(":memory:")
    try:
        con.execute("SET TimeZone = 'UTC'")
        con.execute(f"ATTACH '{str(pit_path).replace(chr(39), chr(39) * 2)}' AS raw (READ_ONLY)")
        _create_tables(con, as_of)
        con.execute("DETACH raw")
    except Exception:
        con.close()
        raise
    return Snapshot(as_of=as_of, con=con, hash=snapshot_hash(con), quality_mix=_quality_mix(con))


def _resolve_path(pit_path: Path | None) -> Path:
    return config.PIT_PATH if pit_path is None else Path(pit_path)


@contextmanager
def freeze(as_of: datetime, pit_path: Path | None = None) -> Iterator[Snapshot]:
    snap = _materialize(as_of, _resolve_path(pit_path))
    try:
        yield snap
    finally:
        snap.con.close()


@lru_cache(maxsize=32)
def _cached_impl(as_of_date: date, path_str: str, mtime_ns: int) -> Snapshot:
    as_of = datetime(as_of_date.year, as_of_date.month, as_of_date.day, 23, 59, 59, tzinfo=UTC)
    return _materialize(as_of, Path(path_str))


def cached_freeze(as_of_date: date) -> Snapshot:
    path = _resolve_path(None)
    mtime = path.stat().st_mtime_ns if path.exists() else 0
    return _cached_impl(as_of_date, str(path), mtime)


def row_counts(snap: Snapshot) -> dict[str, int]:
    out: dict[str, int] = {}
    for table in SNAP_TABLES:
        row = snap.con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        out[table] = int(row[0]) if row is not None else 0
    return out


def _as_dates(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.date
    return pd.Series([pd.Timestamp(v).date() for v in series], index=series.index)


def _adjust_closes(bars: pd.DataFrame, actions: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
    out = bars.sort_values(["ticker", "session_date"]).reset_index(drop=True)
    out["session_date"] = _as_dates(out["session_date"])
    out["close_tr"] = out["close"].astype(float)
    if actions is None or actions.empty:
        return out
    acts = actions.copy()
    acts["ex_date"] = _as_dates(acts["ex_date"])
    acts = acts[acts["ex_date"] <= as_of_date].sort_values(["ticker", "ex_date"])
    for act in acts.itertuples(index=False):
        value = float(act.value)
        if not np.isfinite(value) or value <= 0:
            continue
        prior = (out["ticker"] == act.ticker) & (out["session_date"] < act.ex_date)
        if not prior.any():
            continue
        if str(act.kind) == "split":
            out.loc[prior, "close_tr"] *= 1.0 / value
        elif str(act.kind) == "dividend":
            sub = out.loc[prior]
            prev_close = float(sub["close"].iloc[-1]) if not sub.empty else 0.0
            if prev_close > 0:
                out.loc[prior, "close_tr"] *= 1.0 - value / prev_close
    return out


def bars_tr(snap: Snapshot, tickers: Sequence[str] | None = None) -> pd.DataFrame:
    """Total-return close from raw close + actions with ex_date <= snap.as_of.
    columns: ticker, session_date, known_at, open_known_at, open, close, close_tr, volume"""
    sql = "SELECT ticker, session_date, known_at, open_known_at, open, close, volume FROM bars"
    params: list[object] = []
    if tickers is not None:
        ticker_list = list(tickers)
        if not ticker_list:
            return pd.DataFrame(columns=_BAR_COLS)
        sql += f" WHERE ticker IN ({','.join(['?'] * len(ticker_list))})"
        params = list(ticker_list)
    bars = snap.con.execute(sql, params).fetchdf() if params else snap.con.execute(sql).fetchdf()
    if bars.empty:
        return pd.DataFrame(columns=_BAR_COLS)
    actions = snap.con.execute("SELECT ticker, ex_date, kind, value FROM actions").fetchdf()
    out = _adjust_closes(bars, actions, cal.require_utc(snap.as_of).date())
    return out[_BAR_COLS].sort_values(["ticker", "session_date"]).reset_index(drop=True)


def macro(snap: Snapshot, series: str) -> pd.DataFrame:
    """Latest vintage known at snap.as_of. columns: obs_date, known_at, value"""
    frame = snap.con.execute(
        "SELECT obs_date, known_at, value FROM macro WHERE series = ? ORDER BY obs_date",
        [series],
    ).fetchdf()
    if not frame.empty:
        frame["obs_date"] = _as_dates(frame["obs_date"])
    return frame


def revision_diff(series: str, obs_date: date, path: Path | None = None) -> pd.DataFrame:
    """Every raw vintage for one macro observation (the only raw read path)."""
    con = duckdb.connect(str(_resolve_path(path)), read_only=True)
    try:
        con.execute("SET TimeZone = 'UTC'")
        frame = con.execute(
            "SELECT series, obs_date, known_at, value, source, pit_quality, event_time "
            "FROM pit_macro WHERE series = ? AND obs_date = ? ORDER BY known_at",
            [series, obs_date],
        ).fetchdf()
    finally:
        con.close()
    if not frame.empty:
        frame["obs_date"] = _as_dates(frame["obs_date"])
    return frame


def docs(snap: Snapshot, ticker: str | None = None) -> list[FilingChunk]:
    sql = "SELECT chunk_id, ticker, section, url, text, event_time, known_at FROM docs"
    params: list[object] = []
    if ticker is not None:
        sql += " WHERE ticker = ?"
        params.append(ticker)
    sql += " ORDER BY known_at, chunk_id"
    frame = snap.con.execute(sql, params).fetchdf()
    return [
        FilingChunk(
            chunk_id=str(r.chunk_id), ticker=str(r.ticker),
            period=pd.Timestamp(r.event_time).date().isoformat(), source="SEC EDGAR",
            section=str(r.section), url=str(r.url), text=str(r.text),
        )
        for r in frame.itertuples(index=False)
    ]


_RETRIEVERS: dict[str, HybridRetriever] = {}


def retriever(snap: Snapshot) -> HybridRetriever:
    """BM25 hybrid retriever rebuilt on docs(snap), cached by snap.hash."""
    cached = _RETRIEVERS.get(snap.hash)
    if cached is not None:
        return cached
    chunks = docs(snap)
    if not chunks:
        raise ValueError("snapshot has no documents known at as_of")
    from arthaquant.rag.hybrid import HybridRetriever as Retriever

    built = Retriever(chunks)
    _RETRIEVERS[snap.hash] = built
    return built
