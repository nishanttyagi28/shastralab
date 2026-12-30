"""Deterministic claim verifier: re-execute SQL or resolve doc spans in the snapshot."""

from __future__ import annotations

from typing import Any

import duckdb

from shastralab.hashing import sha256_json, sha256_text
from shastralab.pit.snapshot import Snapshot
from shastralab.rag.agent import _validate_readonly_sql
from shastralab.rag.grounding import verify_claims

from .claims import Claim, Evidence, Verdict
from .evidence import normalize_rows, rows_to_text, run_sql


def _reject(
    claim: Claim,
    reason: str,
    *,
    sql: str | None = None,
    result: list[dict[str, Any]] | None = None,
    span: str | None = None,
) -> Verdict:
    return Verdict(
        claim_id=claim.claim_id,
        verified=False,
        reason=reason,
        sql=sql,
        result=result,
        span=span,
    )


def _verify_sql(claim: Claim, ev: Evidence, snap: Snapshot) -> Verdict:
    if not ev.sql or not ev.sql_sha256:
        return _reject(claim, "UNCITED: SQL evidence missing query or hash")
    try:
        query = _validate_readonly_sql(ev.sql)
    except ValueError as exc:
        return _reject(claim, f"SQL_INVALID: {exc}")
    if sha256_text(query) != ev.sql_sha256:
        return _reject(claim, "SQL_HASH_TAMPER: query hash does not match SQL text")
    try:
        rows = run_sql(snap, query)
    except (ValueError, duckdb.Error) as exc:
        return _reject(claim, f"SQL_INVALID: {exc}", sql=query)
    result_sha = sha256_json(rows)
    if ev.result_sha256 != result_sha:
        return _reject(
            claim, "RESULT_HASH_MISMATCH: re-executed SQL result differs", sql=query
        )
    if ev.result is not None and sha256_json(normalize_rows(ev.result)) != result_sha:
        return _reject(claim, "RESULT_HASH_MISMATCH: stored result was modified", sql=query)
    report = verify_claims(claim.text, rows_to_text(rows))
    if not report.grounded:
        bad = ", ".join(report.hallucinated)
        return _reject(
            claim, f"NUMBER_NOT_IN_RESULT: {bad}", sql=query, result=rows
        )
    return Verdict(
        claim_id=claim.claim_id, verified=True, sql=query, result=rows
    )


def _verify_doc(claim: Claim, ev: Evidence, snap: Snapshot) -> Verdict:
    if ev.chunk_id is None or ev.start is None or ev.end is None:
        return _reject(claim, "UNCITED: doc span missing chunk_id or offsets")
    row = snap.con.execute(
        "SELECT text FROM docs WHERE chunk_id = ? ORDER BY known_at DESC LIMIT 1",
        [ev.chunk_id],
    ).fetchone()
    if row is None:
        return _reject(
            claim,
            f"FUTURE_DOC_SPAN: {ev.chunk_id} not known at snapshot as_of",
        )
    text = str(row[0])
    if ev.start < 0 or ev.end <= ev.start or ev.end > len(text):
        return _reject(claim, "DOC_SPAN_OUT_OF_RANGE")
    span = text[ev.start : ev.end]
    if ev.span_sha256 != sha256_text(span):
        return _reject(claim, "DOC_SPAN_HASH_MISMATCH: span hash does not match")
    report = verify_claims(claim.text, span)
    if not report.grounded:
        bad = ", ".join(report.hallucinated)
        return _reject(claim, f"NUMBER_NOT_IN_DOC_SPAN: {bad}", span=span)
    return Verdict(claim_id=claim.claim_id, verified=True, span=span)


def verify(claim: Claim, snap: Snapshot) -> Verdict:
    ev = claim.evidence
    if ev is None:
        return _reject(claim, "UNCITED: claim has no evidence")
    if ev.kind == "sql":
        return _verify_sql(claim, ev, snap)
    if ev.kind == "doc":
        return _verify_doc(claim, ev, snap)
    return _reject(claim, f"INVALID_EVIDENCE_KIND: {ev.kind}")


def verify_many(claims: list[Claim], snap: Snapshot) -> list[Verdict]:
    return [verify(claim, snap) for claim in claims]


__all__ = ["verify", "verify_many"]
