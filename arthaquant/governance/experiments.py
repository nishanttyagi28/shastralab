"""Insert-only experiment store with canonical run ids and optional ledger linking."""

import hashlib
import json
import math
import sqlite3
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from arthaquant.config import EXPERIMENTS_PATH
from arthaquant.governance.ledger import AuditLedger
from arthaquant.schemas import ExperimentRun


def frame_sha256(df: pd.DataFrame) -> str:
    return hashlib.sha256(
        pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()
    ).hexdigest()


def git_sha() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _canonical_json(body: object) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _connect(path: Path | str) -> sqlite3.Connection:
    db = Path(path)
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            created_at TEXT,
            kind TEXT,
            git_sha TEXT,
            data_sha256 TEXT,
            feature_version TEXT,
            params_json TEXT,
            metrics_json TEXT,
            ledger_hash TEXT
        )
        """
    )
    return conn


def _row_to_run(row: tuple[Any, ...]) -> ExperimentRun:
    return ExperimentRun(
        run_id=str(row[0]),
        created_at=datetime.fromisoformat(str(row[1])),
        kind=str(row[2]),
        git_sha=str(row[3]) if row[3] is not None else None,
        data_sha256=str(row[4]),
        feature_version=str(row[5]),
        params=json.loads(str(row[6])),
        metrics=json.loads(str(row[7])),
        ledger_hash=str(row[8]) if row[8] is not None else None,
    )


def log_run(
    kind: str,
    params: Mapping[str, object],
    metrics: Mapping[str, float],
    *,
    feature_version: str,
    data_sha256: str,
    ledger: AuditLedger | None = None,
    path: Path | str = EXPERIMENTS_PATH,
) -> ExperimentRun:
    created_at = datetime.now(UTC)
    params_json = json.dumps(
        dict(params), sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )
    params_obj = json.loads(params_json)
    metrics_obj: dict[str, float | None] = {}
    for key, value in metrics.items():
        value_f = float(value)
        metrics_obj[str(key)] = value_f if math.isfinite(value_f) else None
    metrics_json = _canonical_json(metrics_obj)
    git = git_sha()

    run_id = hashlib.sha256(
        _canonical_json(
            {
                "created_at": created_at.isoformat(),
                "kind": kind,
                "git_sha": git,
                "data_sha256": data_sha256,
                "feature_version": feature_version,
                "params": params_obj,
                "metrics": metrics_obj,
            }
        ).encode("utf-8")
    ).hexdigest()[:16]

    ledger_hash: str | None = None
    if ledger is not None:
        metrics_sha = hashlib.sha256(metrics_json.encode("utf-8")).hexdigest()
        event = ledger.append(
            "experiments",
            "experiment_logged",
            {
                "run_id": run_id,
                "kind": kind,
                "data_sha256": data_sha256,
                "feature_version": feature_version,
                "metrics_sha256": metrics_sha,
            },
        )
        ledger_hash = event.hash

    conn = _connect(path)
    try:
        conn.execute(
            "INSERT INTO runs (run_id, created_at, kind, git_sha, data_sha256, "
            "feature_version, params_json, metrics_json, ledger_hash) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                created_at.isoformat(),
                kind,
                git,
                data_sha256,
                feature_version,
                params_json,
                metrics_json,
                ledger_hash,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return ExperimentRun(
        run_id=run_id,
        created_at=created_at,
        kind=kind,
        git_sha=git,
        data_sha256=data_sha256,
        feature_version=feature_version,
        params=params_obj,
        metrics=metrics_obj,
        ledger_hash=ledger_hash,
    )


def list_runs(
    kind: str | None = None, limit: int = 50, path: Path | str = EXPERIMENTS_PATH
) -> list[ExperimentRun]:
    conn = _connect(path)
    try:
        sql = (
            "SELECT run_id, created_at, kind, git_sha, data_sha256, feature_version, "
            "params_json, metrics_json, ledger_hash FROM runs"
        )
        args: list[object] = []
        if kind is not None:
            sql += " WHERE kind = ?"
            args.append(kind)
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        args.append(int(limit))
        rows = conn.execute(sql, args).fetchall()
    finally:
        conn.close()
    return [_row_to_run(row) for row in rows]


def get_run(run_id: str, path: Path | str = EXPERIMENTS_PATH) -> ExperimentRun | None:
    conn = _connect(path)
    try:
        row = conn.execute(
            "SELECT run_id, created_at, kind, git_sha, data_sha256, feature_version, "
            "params_json, metrics_json, ledger_hash FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
    finally:
        conn.close()
    return _row_to_run(row) if row is not None else None
