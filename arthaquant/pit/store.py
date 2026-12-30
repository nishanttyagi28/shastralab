"""Append-only writer for the bi-temporal PIT store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import pandas as pd

from arthaquant import config
from arthaquant.data.feature_store import _frame_hash
from arthaquant.governance.ledger import AuditLedger
from arthaquant.hashing import canonical_json, sha256_json

if TYPE_CHECKING:
    from arthaquant.pit.artifacts import Certificate

_ALLOWED = {
    "pit_bars",
    "pit_actions",
    "pit_fund",
    "pit_macro",
    "pit_docs",
    "pit_universe",
    "pit_artifacts",
}
_WITH_INGEST_ID = {"pit_bars", "pit_actions", "pit_fund", "pit_macro", "pit_docs"}
_TS_COLUMNS = {
    "known_at",
    "open_known_at",
    "event_time",
    "added_known_at",
    "removed_known_at",
    "trained_through",
    "started_at",
    "finished_at",
}


def _schema_path() -> Path:
    return Path(__file__).with_name("schema.sql")


def init_store(path: Path | None = None) -> None:
    target = config.PIT_PATH if path is None else Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(target))
    try:
        sql = _schema_path().read_text(encoding="utf-8")
        for stmt in sql.split(";"):
            stmt = stmt.strip()
            if stmt:
                con.execute(stmt)
    finally:
        con.close()


def _check_timestamps(df: pd.DataFrame, table: str) -> None:
    for col in df.columns:
        if col not in _TS_COLUMNS:
            continue
        for value in df[col].dropna():
            ts = pd.Timestamp(value).to_pydatetime()
            if ts.tzinfo is None or ts.utcoffset() is None:
                raise ValueError(f"{table}.{col} contains a naive datetime: {value}")


def _insert(con: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame) -> None:
    con.register("_append_df", df)
    try:
        con.execute(f"INSERT OR IGNORE INTO {table} BY NAME SELECT * FROM _append_df")
    finally:
        con.unregister("_append_df")


def append_rows(
    table: str,
    df: pd.DataFrame,
    source: str,
    path: Path | None = None,
) -> str:
    if table not in _ALLOWED:
        raise ValueError(f"unknown PIT table: {table}")
    target = config.PIT_PATH if path is None else Path(path)
    init_store(target)
    frame = df.copy()
    _check_timestamps(frame, table)
    payload_sha = _frame_hash(frame)
    ingest_id = hashlib.sha256(
        f"{table}:{source}:{payload_sha}".encode()
    ).hexdigest()
    if table in _WITH_INGEST_ID:
        frame["ingest_id"] = ingest_id
    started = datetime.now(UTC)
    con = duckdb.connect(str(target))
    try:
        con.execute("BEGIN")
        _insert(con, table, frame)
        finished = datetime.now(UTC)
        log = pd.DataFrame(
            [
                {
                    "ingest_id": ingest_id,
                    "source": source,
                    "started_at": started,
                    "finished_at": finished,
                    "n_rows": int(len(frame)),
                    "payload_sha256": payload_sha,
                }
            ]
        )
        _insert(con, "ingest_log", log)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()
    return ingest_id


def revision_diff(series: str, obs_date: date, path: Path | None = None) -> pd.DataFrame:
    """Raw macro vintages; delegated to snapshot.py, the only raw-reader module."""
    from arthaquant.pit.snapshot import revision_diff as _revision_diff

    return _revision_diff(series, obs_date, path)


def _resolve_v4_paths(v4_path: Path | None, ledger_path: Path | None) -> tuple[Path, Path]:
    v4 = Path(config.V4_DB_PATH) if v4_path is None else Path(v4_path)
    ledger = Path(config.LEDGER_PATH) if ledger_path is None else Path(ledger_path)
    return v4, ledger


def _connect_v4(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS leakage_certs (
        cert_hash TEXT PRIMARY KEY, subject_sha256 TEXT NOT NULL,
        snapshot_hash TEXT NOT NULL, verdict TEXT NOT NULL,
        body_json TEXT NOT NULL, ledger_seq INTEGER NOT NULL)"""
    )
    return conn


def persist_certificate(
    cert: Certificate,
    v4_path: Path | None = None,
    ledger_path: Path | None = None,
) -> str:
    v4, ledger_file = _resolve_v4_paths(v4_path, ledger_path)
    body_json = canonical_json(cert.model_dump(mode="json"))
    cert_hash = sha256_json(json.loads(body_json))
    conn = _connect_v4(v4)
    try:
        if conn.execute(
            "SELECT 1 FROM leakage_certs WHERE cert_hash = ?", (cert_hash,)
        ).fetchone() is not None:
            return cert_hash
        event = AuditLedger(ledger_file).append(
            "pit.leakage",
            "leakage.certificate",
            {
                "cert_hash": cert_hash,
                "subject_sha256": cert.subject_sha256,
                "snapshot_hash": cert.snapshot_hash,
                "verdict": cert.verdict,
                "n_probes": cert.n_probes,
                "canary_detected": cert.canary_detected,
            },
        )
        conn.execute(
            "INSERT INTO leakage_certs "
            "(cert_hash, subject_sha256, snapshot_hash, verdict, body_json, ledger_seq) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (cert_hash, cert.subject_sha256, cert.snapshot_hash, cert.verdict, body_json,
             int(event.seq)),
        )
        conn.commit()
    finally:
        conn.close()
    return cert_hash


def verify_certificate(
    cert_hash: str,
    v4_path: Path | None = None,
    ledger_path: Path | None = None,
) -> bool:
    v4, ledger_file = _resolve_v4_paths(v4_path, ledger_path)
    if not v4.exists() or not Path(ledger_file).exists():
        return False
    conn = _connect_v4(v4)
    try:
        row = conn.execute(
            "SELECT body_json, ledger_seq, snapshot_hash, verdict "
            "FROM leakage_certs WHERE cert_hash = ?",
            (cert_hash,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return False
    body_json, ledger_seq, snapshot_hash, verdict = row
    try:
        body = json.loads(str(body_json))
    except json.JSONDecodeError:
        return False
    if sha256_json(body) != cert_hash:
        return False
    if str(body.get("snapshot_hash")) != str(snapshot_hash) or str(
        body.get("verdict")
    ) != str(verdict):
        return False
    ledger = AuditLedger(ledger_file)
    if not ledger.verify_chain():
        return False
    matches = [
        ev for ev in ledger.events()
        if ev.seq == int(ledger_seq)
        and ev.action == "leakage.certificate"
        and str(ev.payload.get("cert_hash")) == cert_hash
    ]
    return len(matches) == 1


def certificate_ledger_seq(cert_hash: str, v4_path: Path | None = None) -> int | None:
    v4 = Path(config.V4_DB_PATH) if v4_path is None else Path(v4_path)
    if not v4.exists():
        return None
    conn = _connect_v4(v4)
    try:
        row = conn.execute(
            "SELECT ledger_seq FROM leakage_certs WHERE cert_hash = ?", (cert_hash,)
        ).fetchone()
    finally:
        conn.close()
    return int(row[0]) if row is not None else None
