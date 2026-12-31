"""Governed paper book: promotion receipts, paper fills and kill-switches."""

from __future__ import annotations

import json
import math
import sqlite3
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from shastralab import config
from shastralab.governance.ledger import PolicyViolation
from shastralab.hashing import sha256_json
from shastralab.pit import calendar as cal

INITIAL_NAV = 1.0
_V4_DDL = """
CREATE TABLE IF NOT EXISTS receipts (
  receipt_hash TEXT PRIMARY KEY, kind TEXT NOT NULL, body_json TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('PROPOSED','APPROVED','REVOKED')),
  proposed_at TEXT NOT NULL, approved_by TEXT, approved_at TEXT, ledger_seq INTEGER);
CREATE TABLE IF NOT EXISTS paper_orders (
  order_id TEXT PRIMARY KEY, receipt_hash TEXT NOT NULL, ticker TEXT NOT NULL,
  decided_known_at TEXT NOT NULL, target_weight REAL NOT NULL, status TEXT NOT NULL,
  fill_event_time TEXT, fill_price REAL, cost_bps REAL,
  UNIQUE (receipt_hash, ticker, decided_known_at));
CREATE TABLE IF NOT EXISTS paper_nav (
  as_of TEXT PRIMARY KEY, nav REAL NOT NULL, gross REAL NOT NULL, status TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS killswitch_events (
  event_id TEXT PRIMARY KEY, as_of TEXT NOT NULL, rule TEXT NOT NULL,
  value REAL NOT NULL, threshold REAL NOT NULL, action TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS paper_positions (
  ticker TEXT PRIMARY KEY, qty REAL NOT NULL, avg_price REAL NOT NULL, as_of TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS paper_cash (
  id INTEGER PRIMARY KEY CHECK (id = 1), cash REAL NOT NULL);
CREATE TABLE IF NOT EXISTS paper_state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS paper_runs (
  run_id TEXT PRIMARY KEY, as_of TEXT NOT NULL, receipt_hash TEXT NOT NULL,
  run_hash TEXT NOT NULL, body_json TEXT NOT NULL, ledger_seq INTEGER NOT NULL,
  UNIQUE (as_of, receipt_hash));
CREATE TRIGGER IF NOT EXISTS paper_runs_no_update BEFORE UPDATE ON paper_runs
  BEGIN SELECT RAISE(ABORT, 'paper_runs is immutable'); END;
CREATE TRIGGER IF NOT EXISTS paper_runs_no_delete BEFORE DELETE ON paper_runs
  BEGIN SELECT RAISE(ABORT, 'paper_runs is immutable'); END;
"""

@dataclass(frozen=True)
class GitState:
    sha: str
    clean: bool


class Fill(BaseModel):
    order_id: str
    ticker: str
    target_weight: float
    fill_event_time: str
    fill_price: float
    quantity: float
    cost_bps: float


class TickReport(BaseModel):
    as_of: datetime
    session_date: str
    nav: float
    gross: float
    status: str
    fills: list[Fill] = Field(default_factory=list)
    kill_events: list[str] = Field(default_factory=list)
    ledger_seq: int | None = None


class RebalanceReport(BaseModel):
    receipt_hash: str
    decided_known_at: datetime
    n_orders: int
    order_ids: list[str]
    ledger_seq: int | None = None

def git_head(root: Path | None = None) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root or config.ROOT,
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise PolicyViolation(f"not a git repository: {root or config.ROOT}")
    return proc.stdout.strip()

def is_clean(root: Path | None = None) -> bool:
    proc = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root or config.ROOT,
        capture_output=True, text=True, check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip() == ""

def git_state(root: Path | None = None) -> GitState:
    return GitState(sha=git_head(root), clean=is_clean(root))

def resolve_v4_path(v4_path: Path | None = None) -> Path:
    return Path(config.V4_DB_PATH) if v4_path is None else Path(v4_path)

def resolve_ledger_path(ledger_path: Path | None = None) -> Path:
    return Path(config.LEDGER_PATH) if ledger_path is None else Path(ledger_path)

def connect_v4(v4_path: Path | None = None) -> sqlite3.Connection:
    path = resolve_v4_path(v4_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_V4_DDL)
    return conn

def now_iso() -> str:
    return datetime.now(UTC).isoformat()

def parse_utc_iso(value: str) -> datetime:
    return cal.require_utc(datetime.fromisoformat(value.strip().replace("Z", "+00:00")))

def weights_sha256(weights: Mapping[str, float]) -> str:
    return sha256_json({str(k): float(v) for k, v in weights.items()})


def _get_state(conn: Any, key: str) -> str | None:
    row = conn.execute("SELECT value FROM paper_state WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row is not None else None


def _set_state(conn: Any, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO paper_state (key, value) VALUES (?, ?)", (key, value))


def _load_state(conn: Any) -> tuple[float, dict[str, tuple[float, float]], float, float]:
    row = conn.execute("SELECT cash FROM paper_cash WHERE id = 1").fetchone()
    cash = float(row["cash"]) if row is not None else INITIAL_NAV
    positions = {str(r["ticker"]): (float(r["qty"]), float(r["avg_price"]))
                 for r in conn.execute("SELECT ticker, qty, avg_price FROM paper_positions")}
    last = conn.execute("SELECT nav, gross FROM paper_nav ORDER BY as_of DESC LIMIT 1").fetchone()
    if last is None:
        return cash, positions, INITIAL_NAV, 0.0
    return cash, positions, float(last["nav"]), float(last["gross"])


def _latest_close(bars: pd.DataFrame) -> dict[str, float]:
    frame = bars.dropna(subset=["close"]).sort_values(["ticker", "session_date"])
    tail = frame.groupby("ticker", sort=False).tail(1).itertuples(index=False)
    return {str(r.ticker): float(r.close) for r in tail}

def append_ledger(
    actor: str,
    action: str,
    payload: dict[str, Any],
    *,
    timestamp: datetime | None = None,
    ledger_path: Path | None = None,
) -> int:
    from shastralab.governance.ledger import AuditLedger

    event = AuditLedger(resolve_ledger_path(ledger_path)).append(
        actor, action, payload, timestamp
    )
    return int(event.seq)

def _verify_cert_row(comp: Any, v4_path: Path | None) -> datetime:
    conn = connect_v4(v4_path)
    try:
        try:
            row = conn.execute(
                "SELECT body_json, snapshot_hash, verdict FROM leakage_certs "
                "WHERE cert_hash = ?", (comp.cert_hash,),
            ).fetchone()
        except sqlite3.OperationalError as exc:
            raise PolicyViolation("leakage_certs table missing") from exc
    finally:
        conn.close()
    if row is None:
        raise PolicyViolation("certificate row missing")
    body = json.loads(str(row["body_json"]))
    if sha256_json(body) != comp.cert_hash:
        raise PolicyViolation("certificate body hash mismatch")
    if str(body.get("snapshot_hash")) != comp.snapshot_hash:
        raise PolicyViolation("certificate snapshot hash mismatch")
    if str(body.get("verdict")) != "ZERO_LEAKAGE_DETECTED":
        raise PolicyViolation("certificate verdict is not ZERO_LEAKAGE_DETECTED")
    raw_as_of = body.get("as_of_end") or comp.as_of
    if not raw_as_of:
        raise PolicyViolation("certificate missing as_of_end")
    return parse_utc_iso(str(raw_as_of))

def _verify_trial_row(comp: Any, v4_path: Path | None) -> None:
    conn = connect_v4(v4_path)
    try:
        try:
            row = conn.execute(
                "SELECT verdict, ast_sha256, snapshot_hash, cert_hash, autopsy_json "
                "FROM trials WHERE trial_id = ?", (comp.trial_id,),
            ).fetchone()
        except sqlite3.OperationalError as exc:
            raise PolicyViolation("trials table missing") from exc
    finally:
        conn.close()
    if row is None:
        raise PolicyViolation("trial row missing")
    if str(row["verdict"]) != "PROMOTED":
        raise PolicyViolation("trial is not PROMOTED")
    if str(row["ast_sha256"]) != comp.ast_sha256:
        raise PolicyViolation("trial ast_sha256 mismatch")
    if str(row["snapshot_hash"]) != comp.snapshot_hash:
        raise PolicyViolation("trial snapshot_hash mismatch")
    if row["cert_hash"] is not None and str(row["cert_hash"]) != comp.cert_hash:
        raise PolicyViolation("trial cert_hash mismatch")
    findings = {
        str(f.get("gate")): float(f.get("value"))
        for f in json.loads(str(row["autopsy_json"])).get("findings", [])
    }
    for gate, value in (("G3", comp.pbo), ("G4", comp.dsr), ("G5", comp.rc_p)):
        if gate in findings and not math.isclose(findings[gate], value, rel_tol=1e-6, abs_tol=1e-9):
            raise PolicyViolation(f"trial gate {gate} value mismatch")

from shastralab.paper import book, broker, killswitch, receipts  # noqa: E402
from shastralab.paper.book import STRATEGY_KIND, book_state, rebalance, tick  # noqa: E402
from shastralab.paper.broker import (  # noqa: E402
    AlpacaPaperBroker,
    BrokerAdapter,
    SimulatedBroker,
    broker_from_env,
)
from shastralab.paper.killswitch import (  # noqa: E402
    CusumResult,
    KillEvent,
    book_status,
    cusum_alpha_decay,
    enforce,
    max_drawdown,
    record_event,
    staleness_sessions,
)
from shastralab.paper.receipts import (  # noqa: E402
    ReceiptComponents,
    approve_exact,
    get_receipt,
    load_components,
    propose,
    verify_receipt,
)

__all__ = [
    "AlpacaPaperBroker", "BrokerAdapter", "CusumResult", "Fill", "GitState", "KillEvent",
    "RebalanceReport", "ReceiptComponents", "STRATEGY_KIND", "SimulatedBroker", "TickReport",
    "append_ledger", "approve_exact", "book", "book_state", "book_status", "broker",
    "broker_from_env", "connect_v4", "cusum_alpha_decay", "enforce", "get_receipt",
    "git_head", "git_state", "is_clean", "killswitch", "load_components", "max_drawdown",
    "now_iso", "parse_utc_iso", "propose", "rebalance", "receipts", "record_event",
    "resolve_ledger_path", "resolve_v4_path", "staleness_sessions", "tick", "verify_receipt",
    "weights_sha256",
]
