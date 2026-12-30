"""v4 governance receipts and governed paper book REST endpoints."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from arthaquant.api.v4_common import utc
from arthaquant.governance.ledger import PolicyViolation
from arthaquant.paper import ReceiptComponents, approve_exact, book, book_state, connect_v4, propose
from arthaquant.paper import receipts as receipt_store

router = APIRouter()


class ProposeRequest(BaseModel):
    kind: str = "promotion"
    components: ReceiptComponents


class ApproveRequest(BaseModel):
    receipt_hash: str
    approver: str = "pm"
    confirm: str


class RebalanceRequest(BaseModel):
    receipt_hash: str
    as_of: datetime | None = None
    target_weights: dict[str, float] | None = None


class TickRequest(BaseModel):
    as_of: datetime


def list_receipts(v4_path: Path | None = None) -> list[dict[str, Any]]:
    conn = connect_v4(v4_path)
    try:
        rows = conn.execute(
            "SELECT * FROM receipts ORDER BY proposed_at DESC, receipt_hash"
        ).fetchall()
    finally:
        conn.close()
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["components"] = json.loads(str(item["body_json"]))
        out.append(item)
    return out


def nav_series(v4_path: Path | None = None) -> list[dict[str, Any]]:
    conn = connect_v4(v4_path)
    try:
        rows = conn.execute(
            "SELECT as_of, nav, gross, status FROM paper_nav ORDER BY as_of"
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


def paper_payload(v4_path: Path | None = None) -> dict[str, Any]:
    state = book_state(v4_path)
    state["receipts"] = list_receipts(v4_path)
    state["nav_series"] = nav_series(v4_path)
    return state


def _policy(exc: PolicyViolation) -> HTTPException:
    return HTTPException(status_code=409, detail=str(exc))


@router.post("/governance/propose")
@router.post("/paper/propose")
def governance_propose(req: ProposeRequest) -> dict[str, Any]:
    try:
        receipt_hash = propose(req.kind, req.components)
    except (PolicyViolation, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"receipt_hash": receipt_hash, "kind": req.kind, "status": "PROPOSED"}


@router.post("/governance/approve")
@router.post("/paper/approve")
def governance_approve(req: ApproveRequest) -> dict[str, Any]:
    try:
        approve_exact(req.receipt_hash, req.approver, req.confirm)
    except (PolicyViolation, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"receipt_hash": req.receipt_hash, "status": "APPROVED"}


@router.get("/governance/receipts")
def governance_receipts() -> dict[str, Any]:
    return {"receipts": list_receipts()}


@router.post("/paper/rebalance")
def paper_rebalance(req: RebalanceRequest) -> dict[str, Any]:
    when = utc(req.as_of) if req.as_of is not None else None
    try:
        report = book.rebalance(
            as_of=when, target_weights=req.target_weights,
            receipt_hash=req.receipt_hash,
        )
    except (PolicyViolation, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    payload = report.model_dump(mode="json")
    payload["book"] = paper_payload()
    return payload


@router.post("/paper/tick")
def paper_tick(req: TickRequest) -> dict[str, Any]:
    when = utc(req.as_of)
    try:
        report = book.tick(when)
    except PolicyViolation as exc:
        raise _policy(exc) from exc
    payload = report.model_dump(mode="json")
    payload["book"] = paper_payload()
    return payload


@router.get("/paper/book")
@router.get("/paper/status")
def paper_book() -> dict[str, Any]:
    return paper_payload()


@router.get("/governance/receipt/{receipt_hash}")
def governance_receipt(receipt_hash: str) -> dict[str, Any]:
    row = receipt_store.get_receipt(receipt_hash)
    if row is None:
        raise HTTPException(status_code=404, detail="receipt not found")
    row["components"] = json.loads(str(row["body_json"]))
    return row
