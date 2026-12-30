"""Promotion receipts: propose, approve-exact and component re-verification."""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from arthaquant import config
from arthaquant.governance.ledger import AuditLedger, PolicyViolation
from arthaquant.hashing import canonical_json, sha256_json
from arthaquant.paper import (
    GitState,
    _verify_cert_row,
    _verify_trial_row,
    append_ledger,
    connect_v4,
    git_state,
    now_iso,
    resolve_ledger_path,
    weights_sha256,
)
from arthaquant.pit import calendar as cal
from arthaquant.pit import snapshot


class ReceiptComponents(BaseModel):
    git_sha: str
    snapshot_hash: str
    ast_sha256: str
    cert_hash: str
    trial_id: str
    dsr: float
    pbo: float
    rc_p: float
    agenteval_report_sha256: str
    agenteval_passed: bool
    wargame_survival_at_limit: float
    target_weights: dict[str, float] = Field(default_factory=dict)
    target_weights_sha256: str = ""
    kill_rules: dict[str, float] = Field(default_factory=dict)
    as_of: str | None = None

    @model_validator(mode="after")
    def _bind_weights(self) -> ReceiptComponents:
        if self.target_weights:
            computed = weights_sha256(self.target_weights)
            if not self.target_weights_sha256:
                self.target_weights_sha256 = computed
            elif self.target_weights_sha256 != computed:
                raise ValueError("target_weights_sha256 does not match target_weights")
        return self

def _resolve_git(root: Path | None, state: GitState | None) -> GitState:
    if state is not None:
        return state
    return git_state() if root is None else git_state(root)
def _body_hash(kind: str, body: dict[str, Any]) -> str:
    return sha256_json({"kind": kind, "body": body})


_SNAP_HASHES: dict[tuple[str, int, str], str] = {}


def _recompute_snapshot_hash(as_of: datetime) -> str:
    path = Path(config.PIT_PATH)
    mtime = path.stat().st_mtime_ns if path.exists() else 0
    key = (str(path), mtime, as_of.isoformat())
    if key not in _SNAP_HASHES:
        with snapshot.freeze(cal.require_utc(as_of)) as snap:
            _SNAP_HASHES[key] = snap.hash
    return _SNAP_HASHES[key]
def propose(
    kind: str,
    components: ReceiptComponents,
    *,
    root: Path | None = None,
    git: GitState | None = None,
    v4_path: Path | None = None,
    ledger_path: Path | None = None,
) -> str:
    if not kind.strip():
        raise PolicyViolation("receipt kind required")
    state = _resolve_git(root, git)
    if not state.clean:
        raise PolicyViolation("dirty git tree: receipt proposal refused")
    if components.git_sha != state.sha:
        raise PolicyViolation("git SHA mismatch with receipt components")
    body_json = canonical_json(components.model_dump(mode="json"))
    body = json.loads(body_json)
    receipt_hash = _body_hash(kind, body)
    conn = connect_v4(v4_path)
    try:
        if conn.execute(
            "SELECT 1 FROM receipts WHERE receipt_hash = ?", (receipt_hash,)
        ).fetchone() is not None:
            return receipt_hash
        seq = append_ledger(
            "governance",
            "receipt.propose",
            {"receipt_hash": receipt_hash, "kind": kind,
             "snapshot_hash": components.snapshot_hash, "faithfulness": 1.0},
            ledger_path=ledger_path,
        )
        conn.execute(
            "INSERT INTO receipts (receipt_hash, kind, body_json, status, proposed_at, "
            "ledger_seq) VALUES (?, ?, ?, 'PROPOSED', ?, ?)",
            (receipt_hash, kind, body_json, now_iso(), seq),
        )
        conn.commit()
    finally:
        conn.close()
    return receipt_hash

def _verify_numbers(comp: ReceiptComponents) -> None:
    values = (comp.dsr, comp.pbo, comp.rc_p, comp.wargame_survival_at_limit)
    if not all(math.isfinite(v) for v in values):
        raise PolicyViolation("receipt contains non-finite gate values")
    if not (0.0 <= comp.pbo <= 1.0 and 0.0 <= comp.rc_p <= 1.0):
        raise PolicyViolation("pbo and rc_p must lie in [0, 1]")
    if not 0.0 <= comp.wargame_survival_at_limit <= 1.0:
        raise PolicyViolation("wargame survival must lie in [0, 1]")
    if comp.target_weights and comp.target_weights_sha256 != weights_sha256(comp.target_weights):
        raise PolicyViolation("target_weights_sha256 mismatch")

def _verify_components(
    comp: ReceiptComponents,
    kind: str,
    receipt_hash: str,
    root: Path | None,
    git: GitState | None,
    v4_path: Path | None,
    check_git: bool = True,
) -> None:
    body = json.loads(canonical_json(comp.model_dump(mode="json")))
    if _body_hash(kind, body) != receipt_hash:
        raise PolicyViolation("receipt body hash mismatch")
    if check_git:
        state = _resolve_git(root, git)
        if not state.clean:
            raise PolicyViolation("dirty git tree: receipt approval refused")
        if state.sha != comp.git_sha:
            raise PolicyViolation("git HEAD does not match receipt git_sha")
    _verify_numbers(comp)
    as_of = _verify_cert_row(comp, v4_path)
    _verify_trial_row(comp, v4_path)
    if _recompute_snapshot_hash(as_of) != comp.snapshot_hash:
        raise PolicyViolation("snapshot hash does not recompute to receipt snapshot_hash")

def approve_exact(
    receipt_hash: str,
    approver: str,
    confirm: str,
    *,
    root: Path | None = None,
    git: GitState | None = None,
    v4_path: Path | None = None,
    ledger_path: Path | None = None,
) -> None:
    if confirm != receipt_hash:
        raise PolicyViolation("confirm must equal the exact receipt_hash")
    if not approver.strip():
        raise PolicyViolation("approver required")
    conn = connect_v4(v4_path)
    try:
        row = conn.execute(
            "SELECT kind, body_json, status FROM receipts WHERE receipt_hash = ?",
            (receipt_hash,),
        ).fetchone()
        if row is None:
            raise PolicyViolation("receipt not found")
        if row["status"] == "APPROVED":
            return
        if row["status"] != "PROPOSED":
            raise PolicyViolation("receipt is revoked")
        comp = ReceiptComponents.model_validate(json.loads(str(row["body_json"])))
        if not comp.agenteval_passed:
            raise PolicyViolation("agenteval did not pass")
        _verify_components(comp, str(row["kind"]), receipt_hash, root, git, v4_path)
        seq = append_ledger(
            "governance",
            "receipt.approve",
            {"receipt_hash": receipt_hash, "kind": str(row["kind"]),
             "approver": approver, "snapshot_hash": comp.snapshot_hash,
             "faithfulness": 1.0},
            ledger_path=ledger_path,
        )
        updated = conn.execute(
            "UPDATE receipts SET status = 'APPROVED', approved_by = ?, approved_at = ?, "
            "ledger_seq = ? WHERE receipt_hash = ? AND status = 'PROPOSED'",
            (approver, now_iso(), seq, receipt_hash),
        )
        if updated.rowcount != 1:
            raise PolicyViolation("receipt approval race")
        conn.commit()
    finally:
        conn.close()

def get_receipt(receipt_hash: str, *, v4_path: Path | None = None) -> dict[str, Any] | None:
    conn = connect_v4(v4_path)
    try:
        row = conn.execute(
            "SELECT * FROM receipts WHERE receipt_hash = ?", (receipt_hash,)
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    out = dict(row)
    out["components"] = json.loads(str(out["body_json"]))
    return out

def load_components(
    receipt_hash: str, *, v4_path: Path | None = None
) -> ReceiptComponents | None:
    row = get_receipt(receipt_hash, v4_path=v4_path)
    if row is None:
        return None
    return ReceiptComponents.model_validate(row["components"])

def verify_receipt(
    receipt_hash: str,
    *,
    root: Path | None = None,
    git: GitState | None = None,
    v4_path: Path | None = None,
    ledger_path: Path | None = None,
    check_git: bool = True,
) -> bool:
    try:
        row = get_receipt(receipt_hash, v4_path=v4_path)
        if row is None or row["status"] != "APPROVED" or not row.get("approved_by"):
            return False
        comp = ReceiptComponents.model_validate(row["components"])
        _verify_components(
            comp, str(row["kind"]), receipt_hash, root, git, v4_path, check_git=check_git
        )
        ledger = AuditLedger(resolve_ledger_path(ledger_path))
        return ledger.verify_chain() and any(
            ev.action == "receipt.approve"
            and str(ev.payload.get("receipt_hash")) == receipt_hash
            for ev in ledger.events()
        )
    except (PolicyViolation, ValueError, sqlite3.Error, json.JSONDecodeError):
        return False
