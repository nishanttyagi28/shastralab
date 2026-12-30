"""Weekly historical IC backfill and v4.sqlite persistence helpers."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from arthaquant import config
from arthaquant.hashing import canonical_json, sha256_json
from arthaquant.ic.claims import DebateResult
from arthaquant.ic.evidence import evidence_json
from arthaquant.pit import calendar as cal
from arthaquant.pit.snapshot import bars_tr, freeze

_IC_DDL = """
CREATE TABLE IF NOT EXISTS ic_debates (debate_id TEXT PRIMARY KEY, as_of TEXT NOT NULL,
 ticker TEXT NOT NULL, snapshot_hash TEXT NOT NULL, pooled_prob REAL NOT NULL,
 weights_json TEXT NOT NULL, graph_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ic_claims (claim_id TEXT PRIMARY KEY, debate_id TEXT NOT NULL,
 agent TEXT NOT NULL, round INTEGER NOT NULL, stance TEXT NOT NULL, target_claim_id TEXT,
 text TEXT NOT NULL, evidence_json TEXT NOT NULL, verified INTEGER NOT NULL,
 reject_reason TEXT);
CREATE TABLE IF NOT EXISTS ic_predictions (pred_id TEXT PRIMARY KEY, debate_id TEXT NOT NULL,
 as_of TEXT NOT NULL, ticker TEXT NOT NULL, agent TEXT NOT NULL, horizon_days INTEGER NOT NULL,
 prob_up REAL NOT NULL, resolves_known_at TEXT NOT NULL, outcome INTEGER, log_loss REAL,
 brier REAL);
"""
DEFAULT_TICKERS = ("AAPL", "MSFT", "BTC-USD")


def _resolve_path(v4_path: Path | None) -> Path:
    return Path(config.V4_DB_PATH) if v4_path is None else Path(v4_path)


def _connect(v4_path: Path | None) -> sqlite3.Connection:
    path = _resolve_path(v4_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(_IC_DDL)
    return conn


def init_v4_ic(v4_path: Path | None = None) -> Path:
    conn = _connect(v4_path)
    conn.close()
    return _resolve_path(v4_path)


def _iso(value: datetime | str) -> str:
    if isinstance(value, str):
        return value
    return cal.require_utc(value).isoformat()


def _pred_id(debate_id: str, agent: str, horizon: int) -> str:
    return sha256_json({"debate_id": debate_id, "agent": agent, "horizon_days": horizon})


def save_debate(result: DebateResult, v4_path: Path | None = None) -> None:
    conn = _connect(v4_path)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO ic_debates (debate_id, as_of, ticker, snapshot_hash, "
            "pooled_prob, weights_json, graph_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (result.debate_id, result.as_of.isoformat(), result.ticker, result.snapshot_hash,
             float(result.pooled_prob), canonical_json(result.weights),
             canonical_json(result.graph)),
        )
        verdicts = {v.claim_id: v for v in result.verdicts}
        for claim in result.claims:
            verdict = verdicts.get(claim.claim_id)
            verified = claim.verified if claim.verified is not None else bool(
                verdict and verdict.verified)
            reason = claim.reject_reason
            if reason is None and verdict is not None:
                reason = verdict.reason
            conn.execute(
                "INSERT OR REPLACE INTO ic_claims (claim_id, debate_id, agent, round, "
                "stance, target_claim_id, text, evidence_json, verified, reject_reason) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (claim.claim_id, result.debate_id, claim.agent, claim.round, claim.stance,
                 claim.target_claim_id, claim.text, evidence_json(claim.evidence),
                 int(bool(verified)), reason),
            )
        resolves = (result.as_of + timedelta(days=result.horizon_days)).isoformat()
        for view in result.views:
            conn.execute(
                "INSERT OR IGNORE INTO ic_predictions (pred_id, debate_id, as_of, ticker, "
                "agent, horizon_days, prob_up, resolves_known_at, outcome, log_loss, brier) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL)",
                (_pred_id(result.debate_id, view.agent, result.horizon_days),
                 result.debate_id, result.as_of.isoformat(), result.ticker, view.agent,
                 result.horizon_days, float(view.prob_up), resolves),
            )
        conn.commit()
    finally:
        conn.close()


def _log_loss_one(prob: float, outcome: int) -> float:
    p = min(1.0 - 1e-15, max(1e-15, float(prob)))
    return float(-(outcome * math.log(p) + (1 - outcome) * math.log(1.0 - p)))


def resolve_predictions(
    debate_id: str, resolves_known_at: datetime | str, outcome: int | None,
    v4_path: Path | None = None,
) -> int:
    conn = _connect(v4_path)
    try:
        rows = conn.execute(
            "SELECT pred_id, prob_up FROM ic_predictions WHERE debate_id = ?", (debate_id,)
        ).fetchall()
        changed = 0
        for pred_id, prob in rows:
            loss = brier = None
            if outcome is not None:
                p, o = float(prob), int(outcome)
                loss, brier = _log_loss_one(p, o), (p - o) ** 2
            conn.execute(
                "UPDATE ic_predictions SET resolves_known_at = ?, outcome = ?, "
                "log_loss = ?, brier = ? WHERE pred_id = ?",
                (_iso(resolves_known_at), outcome, loss, brier, pred_id),
            )
            changed += 1
        conn.commit()
    finally:
        conn.close()
    return changed


def _parse_ts(text: str) -> datetime:
    return cal.require_utc(datetime.fromisoformat(str(text).replace("Z", "+00:00")))


def load_resolved_predictions(
    *, as_of: datetime | None = None, v4_path: Path | None = None
) -> list[dict[str, Any]]:
    path = _resolve_path(v4_path)
    if not path.exists():
        return []
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        try:
            rows = conn.execute(
                "SELECT * FROM ic_predictions WHERE outcome IS NOT NULL"
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    finally:
        conn.close()
    out = [dict(row) for row in rows]
    if as_of is not None:
        cutoff = cal.require_utc(as_of)
        out = [r for r in out if _parse_ts(str(r["resolves_known_at"])) <= cutoff]
    return out


def _weekly_fridays(start: date, end: date) -> list[date]:
    first = start + timedelta(days=(4 - start.weekday()) % 7)
    out: list[date] = []
    current = first
    while current <= end:
        out.append(current)
        current += timedelta(days=7)
    return out


def _day(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.Timestamp(value).date()


def _resolution(
    final_bars: pd.DataFrame, ticker: str, decision: date, horizon: int
) -> tuple[str, int | None]:
    frame = final_bars[final_bars["ticker"] == ticker].sort_values("session_date")
    days = [_day(v) for v in frame["session_date"]]
    eligible = [i for i, day in enumerate(days) if day <= decision]
    if not eligible:
        estimate = datetime(decision.year, decision.month, decision.day, tzinfo=UTC)
        return (estimate + timedelta(days=horizon)).isoformat(), None
    base = eligible[-1]
    target = base + horizon
    if target >= len(frame):
        estimate = datetime(decision.year, decision.month, decision.day, tzinfo=UTC)
        return (estimate + timedelta(days=horizon)).isoformat(), None
    close = frame["close_tr"].to_numpy(dtype=float)
    outcome = int(close[target] > close[base])
    known = cal.require_utc(pd.Timestamp(frame["known_at"].iloc[target]).to_pydatetime())
    return known.isoformat(), outcome


def backfill_weekly(
    start: date | None = None, end: date | None = None,
    tickers: Sequence[str] | None = None, horizon_days: int = 20, *,
    v4_path: Path | None = None,
) -> int:
    from arthaquant.ic.debate import run_debate

    names = list(DEFAULT_TICKERS if tickers is None else tickers)
    far = datetime(2100, 1, 1, tzinfo=UTC)
    with freeze(far) as final_snap:
        final_bars = bars_tr(final_snap, names)
    days = [_day(v) for v in final_bars["session_date"]]
    begin = min(days) if start is None else start
    finish = max(days) if end is None else end
    init_v4_ic(v4_path)
    count = 0
    for friday in _weekly_fridays(begin, finish):
        as_of = datetime(friday.year, friday.month, friday.day, 23, 59, 59, tzinfo=UTC)
        with freeze(as_of) as snap:
            for ticker in names:
                result = run_debate(
                    snap, ticker, horizon_days, persist=True, v4_path=v4_path
                )
                resolves, outcome = _resolution(final_bars, ticker, friday, horizon_days)
                if outcome is not None:
                    resolve_predictions(result.debate_id, resolves, outcome, v4_path=v4_path)
                count += 1
    return count


__all__ = [
    "DEFAULT_TICKERS", "backfill_weekly", "init_v4_ic", "load_resolved_predictions",
    "resolve_predictions", "save_debate",
]
