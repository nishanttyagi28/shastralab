from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path
from typing import cast

from shastralab.schemas import AuditEvent

GENESIS_HASH = "0" * 64
MIN_SIGNAL_FAITHFULNESS = 0.85
REDACTED = "[REDACTED]"

_AS_OF_KEYS = frozenset({"as_of", "as_of_date", "decision_date"})
_DATA_DATE_KEYS = frozenset(
    {
        "date",
        "data_end",
        "end_date",
        "period_end",
        "observed_at",
        "known_at",
        "effective_date",
        "last_date",
        "market_date",
        "event_date",
    }
)
_TRADE_WORDS = ("trade", "signal", "order", "rebalance")
_SECRET_KEY = re.compile(
    r"(?:pass(?:word|wd)?|secret|token|api[_-]?key|apikey|authorization|credential|"
    r"private[_-]?key|access[_-]?key|client[_-]?secret)",
    re.IGNORECASE,
)
_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(?:bearer|token)\s+[A-Za-z0-9._\-]{8,}"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{10,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)\b(?:api[_-]?key|secret|password|passwd|token)\b\s*[:=]\s*\S+"),
    re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        re.DOTALL,
    ),
)


class PolicyViolation(ValueError):
    pass


def default_ledger_path() -> Path:
    return Path(tempfile.gettempdir()) / "shastralab" / "audit_ledger.sqlite"


def _redact(value: object) -> object:
    if isinstance(value, dict):
        return {
            str(k): (REDACTED if _SECRET_KEY.search(str(k)) else _redact(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(v) for v in value]
    if isinstance(value, str):
        text = value
        for pattern in _SECRET_PATTERNS:
            text = pattern.sub(REDACTED, text)
        return text
    return value


def _canonical_json(body: object) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _event_hash(
    seq: int,
    timestamp: str,
    actor: str,
    action: str,
    payload: object,
    prev_hash: str,
) -> str:
    body = {
        "seq": seq,
        "timestamp": timestamp,
        "actor": actor,
        "action": action,
        "payload": payload,
        "prev_hash": prev_hash,
    }
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def _parse_date(value: object) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        match = re.match(r"^\s*(\d{4})-(\d{2})-(\d{2})", value)
        if match:
            try:
                return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
            except ValueError:
                return None
    return None


def _flatten_items(payload: dict[str, object]) -> list[tuple[str, object]]:
    items: list[tuple[str, object]] = []
    stack: list[dict[str, object]] = [payload]
    while stack:
        current = stack.pop()
        for key, value in current.items():
            items.append((str(key).lower(), value))
            if isinstance(value, dict):
                stack.append(cast(dict[str, object], value))
    return items


def _check_lookahead(payload: dict[str, object], record_date: date) -> None:
    items = _flatten_items(payload)
    as_of_dates = [
        parsed
        for key, value in items
        if key in _AS_OF_KEYS
        for parsed in [_parse_date(value)]
        if parsed is not None
    ]
    if not as_of_dates:
        return
    as_of = min(as_of_dates)
    if as_of > record_date:
        raise PolicyViolation(
            f"lookahead leakage: as_of {as_of.isoformat()} is after record date "
            f"{record_date.isoformat()}"
        )
    for key, value in items:
        if key not in _DATA_DATE_KEYS:
            continue
        observed = _parse_date(value)
        if observed is not None and observed > as_of:
            raise PolicyViolation(
                f"lookahead leakage: {key}={observed.isoformat()} exceeds as_of {as_of.isoformat()}"
            )


def _check_trade_signal(action: str, payload: dict[str, object]) -> None:
    act = action.lower()
    is_signal = any(word in act for word in _TRADE_WORDS) or bool(payload.get("trade_signal"))
    if not is_signal:
        return
    faith = payload.get("faithfulness")
    if isinstance(faith, bool) or not isinstance(faith, (int, float)):
        raise PolicyViolation("trade signal blocked: missing numeric faithfulness score")
    if float(faith) < MIN_SIGNAL_FAITHFULNESS:
        raise PolicyViolation(
            f"trade signal blocked: faithfulness {float(faith):.4f} below "
            f"{MIN_SIGNAL_FAITHFULNESS}"
        )


class AuditLedger:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else default_ledger_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    seq INTEGER PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    hash TEXT NOT NULL
                )
                """
            )
        finally:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30.0, isolation_level=None)

    def append(
        self,
        actor: str,
        action: str,
        payload: dict[str, object],
        timestamp: datetime | None = None,
    ) -> AuditEvent:
        if timestamp is None:
            ts = datetime.now(UTC)
        elif timestamp.tzinfo is None:
            ts = timestamp.replace(tzinfo=UTC)
        else:
            ts = timestamp.astimezone(UTC)
        redacted = cast(dict[str, object], _redact(dict(payload)))
        _check_lookahead(redacted, ts.date())
        _check_trade_signal(action, redacted)
        timestamp_iso = ts.isoformat()
        payload_json = json.dumps(
            redacted, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
        )
        payload_obj = cast(dict[str, object], json.loads(payload_json))

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT seq, hash FROM audit_events ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            seq = 1 if row is None else int(row[0]) + 1
            prev_hash = GENESIS_HASH if row is None else str(row[1])
            event_hash = _event_hash(seq, timestamp_iso, actor, action, payload_obj, prev_hash)
            conn.execute(
                "INSERT INTO audit_events "
                "(seq, timestamp, actor, action, payload, prev_hash, hash) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (seq, timestamp_iso, actor, action, payload_json, prev_hash, event_hash),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        return AuditEvent(
            seq=seq,
            timestamp=ts,
            actor=actor,
            action=action,
            payload=payload_obj,
            prev_hash=prev_hash,
            hash=event_hash,
        )

    def events(self) -> list[AuditEvent]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT seq, timestamp, actor, action, payload, prev_hash, hash "
                "FROM audit_events ORDER BY seq"
            ).fetchall()
        finally:
            conn.close()
        return [
            AuditEvent(
                seq=int(row[0]),
                timestamp=datetime.fromisoformat(str(row[1])),
                actor=str(row[2]),
                action=str(row[3]),
                payload=cast(dict[str, object], json.loads(row[4])),
                prev_hash=str(row[5]),
                hash=str(row[6]),
            )
            for row in rows
        ]

    def verify_chain(self) -> bool:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT seq, timestamp, actor, action, payload, prev_hash, hash "
                "FROM audit_events ORDER BY seq"
            ).fetchall()
        finally:
            conn.close()
        prev = GENESIS_HASH
        for expected_seq, row in enumerate(rows, start=1):
            seq, ts, actor, action, payload_json, prev_hash, stored_hash = row
            if int(seq) != expected_seq or str(prev_hash) != prev:
                return False
            try:
                payload_obj = json.loads(payload_json)
            except (json.JSONDecodeError, TypeError):
                return False
            if not isinstance(payload_obj, dict):
                return False
            expected = _event_hash(
                expected_seq, str(ts), str(actor), str(action), payload_obj, str(prev_hash)
            )
            if expected != str(stored_hash):
                return False
            prev = str(stored_hash)
        return True


if __name__ == "__main__":
    ledger = AuditLedger()
    print(
        f"ledger={ledger.path} events={len(ledger.events())} "
        f"chain_valid={ledger.verify_chain()}"
    )
