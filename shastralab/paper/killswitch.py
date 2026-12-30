"""Paper-book kill-switch: CUSUM alpha decay, drawdown and staleness tripwires."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel

from shastralab.governance.ledger import PolicyViolation
from shastralab.hashing import sha256_json
from shastralab.paper import INITIAL_NAV, append_ledger, connect_v4
from shastralab.pit import calendar as cal

MAX_DRAWDOWN = 0.20
CUSUM_THRESHOLD = 5.0
CUSUM_SLACK = 0.5
MAX_STALE_SESSIONS = 2
DEFAULT_RULES: dict[str, float] = {
    "max_drawdown": MAX_DRAWDOWN,
    "cusum_threshold": CUSUM_THRESHOLD,
    "cusum_slack": CUSUM_SLACK,
    "cusum_target_mean": 0.0,
    "max_stale_sessions": float(MAX_STALE_SESSIONS),
}

@dataclass(frozen=True)
class CusumResult:
    statistic: float
    threshold: float
    triggered: bool
    trigger_index: int | None

class KillEvent(BaseModel):
    event_id: str
    as_of: str
    rule: str
    value: float
    threshold: float
    action: str

def _ret_array(returns: Sequence[float] | pd.Series) -> np.ndarray:
    arr = np.asarray(list(returns), dtype=float) if not isinstance(
        returns, pd.Series
    ) else returns.to_numpy(dtype=float)
    return arr[np.isfinite(arr)]

def cusum_alpha_decay(
    returns: Sequence[float] | pd.Series,
    *,
    target_mean: float = 0.0,
    sigma: float | None = None,
    slack: float = CUSUM_SLACK,
    threshold: float = CUSUM_THRESHOLD,
) -> CusumResult:
    arr = _ret_array(returns)
    if arr.size == 0:
        return CusumResult(0.0, float(threshold), False, None)
    if sigma is None:
        sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        sigma = sd if sd > 1e-12 else max(abs(target_mean), abs(float(np.mean(arr))), 0.01)
    scale = max(abs(float(sigma)), 1e-12)
    stat, peak, trigger = 0.0, 0.0, None
    for i, value in enumerate(arr):
        stat = max(0.0, stat + (float(target_mean) - float(value)) / scale - float(slack))
        peak = max(peak, stat)
        if trigger is None and stat >= float(threshold):
            trigger = i
    return CusumResult(peak, float(threshold), trigger is not None, trigger)

def max_drawdown(nav: Sequence[float] | pd.Series) -> float:
    arr = _ret_array(nav)
    if arr.size == 0:
        return 0.0
    peaks = np.maximum.accumulate(np.where(arr > 0.0, arr, np.nan))
    if not np.isfinite(peaks).any():
        return 0.0
    dd = 1.0 - arr / peaks
    return float(np.nanmax(dd))

def staleness_sessions(latest_session: date | datetime | pd.Timestamp, as_of: datetime) -> int:
    as_of = cal.require_utc(as_of)
    latest = latest_session.date() if isinstance(latest_session, datetime) else latest_session
    if latest >= as_of.date():
        return 0
    start = (latest + timedelta(days=1)).isoformat()
    end = (as_of.date() + timedelta(days=1)).isoformat()
    return int(np.busday_count(start, end))

def set_rules(rules: Mapping[str, float], *, v4_path: Path | None = None) -> None:
    conn = connect_v4(v4_path)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO paper_state (key, value) VALUES ('kill_rules', ?)",
            (json.dumps({str(k): float(v) for k, v in rules.items()}, sort_keys=True),),
        )
        conn.commit()
    finally:
        conn.close()

def rules_for(v4_path: Path | None = None) -> dict[str, float]:
    merged = dict(DEFAULT_RULES)
    conn = connect_v4(v4_path)
    try:
        row = conn.execute(
            "SELECT value FROM paper_state WHERE key = 'kill_rules'"
        ).fetchone()
    finally:
        conn.close()
    if row is not None:
        merged.update({str(k): float(v) for k, v in json.loads(str(row["value"])).items()})
    return merged

def record_event(
    as_of: datetime,
    rule: str,
    value: float,
    threshold: float,
    action: str = "HALTED",
    *,
    v4_path: Path | None = None,
    ledger_path: Path | None = None,
) -> KillEvent:
    as_of = cal.require_utc(as_of)
    iso = as_of.isoformat()
    event_id = sha256_json({"as_of": iso, "rule": rule, "action": action})
    conn = connect_v4(v4_path)
    try:
        row = conn.execute(
            "SELECT * FROM killswitch_events WHERE event_id = ?", (event_id,)).fetchone()
        if row is None:
            append_ledger(
                "risk", "paper.killswitch",
                {"event_id": event_id, "rule": rule, "value": float(value),
                 "threshold": float(threshold), "action": action, "as_of": iso,
                 "faithfulness": 1.0},
                timestamp=as_of, ledger_path=ledger_path)
            conn.execute(
                "INSERT INTO killswitch_events (event_id, as_of, rule, value, threshold, "
                "action) VALUES (?, ?, ?, ?, ?, ?)",
                (event_id, iso, rule, float(value), float(threshold), action))
            conn.commit()
            row = conn.execute(
                "SELECT * FROM killswitch_events WHERE event_id = ?", (event_id,)).fetchone()
    finally:
        conn.close()
    assert row is not None
    return KillEvent(**dict(row))

def events(v4_path: Path | None = None) -> list[KillEvent]:
    conn = connect_v4(v4_path)
    try:
        rows = conn.execute(
            "SELECT * FROM killswitch_events ORDER BY as_of, event_id"
        ).fetchall()
    finally:
        conn.close()
    return [KillEvent(**dict(row)) for row in rows]

def book_status(v4_path: Path | None = None) -> str:
    conn = connect_v4(v4_path)
    try:
        row = conn.execute(
            "SELECT 1 FROM killswitch_events WHERE action = 'HALTED' LIMIT 1"
        ).fetchone()
    finally:
        conn.close()
    return "HALTED" if row is not None else "ACTIVE"

def enforce(
    as_of: datetime,
    nav_series: Sequence[float] | pd.Series,
    returns: Sequence[float] | pd.Series,
    rules: Mapping[str, float] | None = None,
    *,
    v4_path: Path | None = None,
    ledger_path: Path | None = None,
) -> list[KillEvent]:
    as_of = cal.require_utc(as_of)
    merged = rules_for(v4_path)
    if rules:
        merged.update({str(k): float(v) for k, v in rules.items()})
    triggered: list[KillEvent] = []
    dd = max_drawdown(nav_series)
    limit = float(merged.get("max_drawdown", MAX_DRAWDOWN))
    if dd >= limit:
        triggered.append(record_event(
            as_of, "DRAWDOWN", dd, limit, v4_path=v4_path, ledger_path=ledger_path))
    cus = cusum_alpha_decay(
        returns, target_mean=float(merged.get("cusum_target_mean", 0.0)),
        slack=float(merged.get("cusum_slack", CUSUM_SLACK)),
        threshold=float(merged.get("cusum_threshold", CUSUM_THRESHOLD)))
    if cus.triggered:
        triggered.append(record_event(
            as_of, "CUSUM", cus.statistic, cus.threshold,
            v4_path=v4_path, ledger_path=ledger_path))
    return triggered


def check_stale(
    as_of: datetime, latest_session: date | datetime | pd.Timestamp,
    *, v4_path: Path | None = None, ledger_path: Path | None = None,
) -> dict[str, float]:
    rules = rules_for(v4_path)
    stale = staleness_sessions(latest_session, as_of)
    max_stale = int(rules.get("max_stale_sessions", MAX_STALE_SESSIONS))
    if stale > max_stale:
        record_event(
            as_of, "STALE", float(stale), float(max_stale),
            v4_path=v4_path, ledger_path=ledger_path)
        raise PolicyViolation(f"stale data: {stale} sessions behind limit {max_stale}")
    return rules


def book_state(v4_path: Path | None = None) -> dict[str, Any]:
    conn = connect_v4(v4_path)
    try:
        nav_row = conn.execute("SELECT * FROM paper_nav ORDER BY as_of DESC LIMIT 1").fetchone()
        positions = [dict(r) for r in conn.execute(
            "SELECT * FROM paper_positions ORDER BY ticker")]
        orders = [dict(r) for r in conn.execute(
            "SELECT * FROM paper_orders ORDER BY decided_known_at DESC, ticker LIMIT 200")]
    finally:
        conn.close()
    return {
        "status": book_status(v4_path),
        "nav": float(nav_row["nav"]) if nav_row is not None else INITIAL_NAV,
        "gross": float(nav_row["gross"]) if nav_row is not None else 0.0,
        "as_of": str(nav_row["as_of"]) if nav_row is not None else None,
        "positions": positions,
        "orders": orders,
        "kill_events": [e.model_dump() for e in events(v4_path)],
    }

__all__ = [
    "CUSUM_SLACK", "CUSUM_THRESHOLD", "DEFAULT_RULES", "MAX_DRAWDOWN", "MAX_STALE_SESSIONS",
    "CusumResult", "KillEvent", "book_state", "book_status", "check_stale",
    "cusum_alpha_decay", "enforce", "events", "max_drawdown", "record_event", "rules_for",
    "set_rules", "staleness_sessions",
]
