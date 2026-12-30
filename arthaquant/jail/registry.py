"""Persistent trial registry in data/v4.sqlite (never deletable, idempotent)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from arthaquant import config
from arthaquant.hashing import sha256_json

_TRIALS_DDL = """
CREATE TABLE IF NOT EXISTS trials (
  trial_id TEXT PRIMARY KEY, family TEXT NOT NULL, dsl_text TEXT NOT NULL,
  ast_sha256 TEXT NOT NULL, snapshot_hash TEXT NOT NULL, cert_hash TEXT,
  created_at TEXT NOT NULL, metrics_json TEXT NOT NULL,
  verdict TEXT NOT NULL CHECK (verdict IN ('PROMOTED','JAILED')),
  autopsy_json TEXT NOT NULL, oos_returns_path TEXT NOT NULL,
  UNIQUE (ast_sha256, snapshot_hash)
)
"""


def _resolve(path: Path | None) -> Path:
    return Path(config.V4_DB_PATH) if path is None else Path(path)


def connect(path: Path | None = None) -> sqlite3.Connection:
    target = _resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute(_TRIALS_DDL)
    return conn


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def trial_id_for(ast_sha256: str, snapshot_hash: str) -> str:
    return sha256_json({"ast_sha256": ast_sha256, "snapshot_hash": snapshot_hash})


def find_trial(
    ast_sha256: str, snapshot_hash: str, path: Path | None = None
) -> dict[str, Any] | None:
    conn = connect(path)
    try:
        row = conn.execute(
            "SELECT * FROM trials WHERE ast_sha256 = ? AND snapshot_hash = ?",
            (ast_sha256, snapshot_hash),
        ).fetchone()
    finally:
        conn.close()
    return dict(row) if row is not None else None


def save_trial(row: Mapping[str, Any], path: Path | None = None) -> dict[str, Any]:
    cols = (
        "trial_id", "family", "dsl_text", "ast_sha256", "snapshot_hash", "cert_hash",
        "created_at", "metrics_json", "verdict", "autopsy_json", "oos_returns_path",
    )
    conn = connect(path)
    try:
        conn.execute(
            f"INSERT OR IGNORE INTO trials ({', '.join(cols)}) "
            f"VALUES ({', '.join(['?'] * len(cols))})",
            tuple(row[c] for c in cols),
        )
        conn.commit()
        saved = conn.execute(
            "SELECT * FROM trials WHERE ast_sha256 = ? AND snapshot_hash = ?",
            (row["ast_sha256"], row["snapshot_hash"]),
        ).fetchone()
    finally:
        conn.close()
    assert saved is not None
    return dict(saved)


def n_trials(family: str, path: Path | None = None) -> int:
    conn = connect(path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM trials WHERE family = ?", (family,)
        ).fetchone()
    finally:
        conn.close()
    return int(row[0]) if row is not None else 0


def list_trials(family: str | None = None, path: Path | None = None) -> list[dict[str, Any]]:
    conn = connect(path)
    try:
        if family is None:
            rows = conn.execute("SELECT * FROM trials ORDER BY created_at, trial_id").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM trials WHERE family = ? ORDER BY created_at, trial_id",
                (family,),
            ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def write_oos_returns(trial_id: str, returns: pd.Series, path: Path | None = None) -> str:
    target = _resolve(path)
    out_dir = target.parent / "jail_oos"
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{trial_id}.parquet"
    returns.rename("return").to_frame().to_parquet(dest)
    return str(dest)


def read_oos_returns(oos_path: str | Path) -> pd.Series:
    frame = pd.read_parquet(oos_path)
    return frame["return"]


def list_oos_returns(family: str, path: Path | None = None) -> list[tuple[str, pd.Series]]:
    out: list[tuple[str, pd.Series]] = []
    for row in list_trials(family, path):
        oos = Path(str(row["oos_returns_path"]))
        if oos.exists():
            out.append((str(row["trial_id"]), read_oos_returns(oos)))
    return out


def parse_json(text: str) -> Any:
    return json.loads(str(text))
