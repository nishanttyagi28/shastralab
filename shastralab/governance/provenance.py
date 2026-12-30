from __future__ import annotations

from datetime import date, datetime
from typing import Literal, cast

from pydantic import BaseModel

from shastralab.governance.ledger import AuditLedger

Action = Literal["BUY", "SELL", "HOLD"]
_ACTIONS = ("BUY", "SELL", "HOLD")
_DECISION_ACTION = "decision_provenance"


class DecisionProvenance(BaseModel):
    signal_id: str
    as_of: date
    ticker: str
    action: Action
    position: float
    model_version: str
    feature_version: str
    rag_context_hash: str = ""
    rationale: str = ""
    ledger_seq: int = 0
    ledger_hash: str = ""


def _as_date(value: date | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value[:10])


def _normalize_action(value: str) -> Action:
    action = value.upper()
    if action not in _ACTIONS:
        raise ValueError(f"invalid action {value!r}; expected one of {_ACTIONS}")
    return cast(Action, action)


def record_decision(
    ledger: AuditLedger,
    signal_id: str,
    as_of: date | str,
    ticker: str,
    action: str,
    position: float,
    model_version: str,
    feature_version: str,
    rag_context_hash: str = "",
    rationale: str = "",
    *,
    actor: str = "signal-engine",
    timestamp: datetime | None = None,
) -> DecisionProvenance:
    decision_date = _as_date(as_of)
    normalized = _normalize_action(action)
    payload: dict[str, object] = {
        "signal_id": signal_id,
        "as_of": decision_date.isoformat(),
        "ticker": ticker,
        "action": normalized,
        "position": float(position),
        "model_version": model_version,
        "feature_version": feature_version,
        "rag_context_hash": rag_context_hash,
        "rationale": rationale,
    }
    event = ledger.append(actor, _DECISION_ACTION, payload, timestamp=timestamp)
    return DecisionProvenance(
        signal_id=signal_id,
        as_of=decision_date,
        ticker=ticker,
        action=normalized,
        position=float(position),
        model_version=model_version,
        feature_version=feature_version,
        rag_context_hash=rag_context_hash,
        rationale=rationale,
        ledger_seq=event.seq,
        ledger_hash=event.hash,
    )


def get_provenance_chain(
    ledger: AuditLedger, ticker: str | None = None, limit: int = 50
) -> list[DecisionProvenance]:
    if not ledger.verify_chain():
        raise ValueError("audit ledger hash chain verification failed")
    if limit <= 0:
        return []
    events = [e for e in ledger.events() if e.action == _DECISION_ACTION]
    if ticker is not None:
        events = [e for e in events if str(e.payload.get("ticker")) == ticker]
    events = events[-limit:]
    chain: list[DecisionProvenance] = []
    for event in events:
        data = dict(event.payload)
        data["ledger_seq"] = event.seq
        data["ledger_hash"] = event.hash
        chain.append(DecisionProvenance.model_validate(data))
    return chain
