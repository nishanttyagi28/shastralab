from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from arthaquant.ic import (
    AGENT_NAMES,
    Claim,
    debate_id_for,
    hedge_weights,
    log_pool,
    run_debate,
    span_evidence,
    sql_evidence,
    verify,
)
from arthaquant.ic.evidence import evidence_text
from arthaquant.pit import snapshot

T_EARLY = datetime(2020, 3, 11, 21, 0, tzinfo=UTC)
T_LATE = datetime(2021, 12, 31, 23, 59, tzinfo=UTC)


@pytest.fixture(scope="module")
def snap_early(pit_store: Path):
    with snapshot.freeze(T_EARLY) as snap:
        yield snap


@pytest.fixture(scope="module")
def snap_late(pit_store: Path):
    with snapshot.freeze(T_LATE) as snap:
        yield snap


def test_uncited_claim_rejected(snap_early: snapshot.Snapshot) -> None:
    claim = Claim(agent="Bull", text="BTC will rally tomorrow.")
    verdict = verify(claim, snap_early)
    assert verdict.verified is False
    assert verdict.reason is not None and "UNCITED" in verdict.reason
    assert verdict.ok is False


def test_sql_hash_tamper_rejected(snap_early: snapshot.Snapshot) -> None:
    ev = sql_evidence(snap_early, "SELECT 3 AS n ORDER BY n")
    assert "3" in evidence_text(ev)
    tampered_hash = ev.model_copy(update={"sql_sha256": "0" * 64})
    claim = Claim(agent="Skeptic", text="There are 3 cases.", evidence=tampered_hash)
    verdict = verify(claim, snap_early)
    assert verdict.verified is False
    assert verdict.reason is not None and "SQL_HASH_TAMPER" in verdict.reason
    tampered_sql = ev.model_copy(update={"sql": "SELECT 4 AS n ORDER BY n"})
    again = verify(claim.model_copy(update={"evidence": tampered_sql}), snap_early)
    assert again.verified is False
    assert again.reason is not None and "SQL_HASH_TAMPER" in again.reason


def test_number_not_in_sql_result_rejected(snap_early: snapshot.Snapshot) -> None:
    ev = sql_evidence(snap_early, "SELECT 3 AS n ORDER BY n")
    claim = Claim(agent="Skeptic", text="There are 3 cases and 98765 misses.", evidence=ev)
    verdict = verify(claim, snap_early)
    assert verdict.verified is False
    assert verdict.reason is not None and "NUMBER_NOT_IN_RESULT" in verdict.reason
    assert "98765" in verdict.reason
    good = Claim(agent="Skeptic", text="There are 3 cases.", evidence=ev)
    assert verify(good, snap_early).verified is True


def test_future_doc_span_rejected(
    snap_early: snapshot.Snapshot, snap_late: snapshot.Snapshot
) -> None:
    row = snap_late.con.execute(
        "SELECT chunk_id, text FROM docs ORDER BY known_at LIMIT 1"
    ).fetchone()
    assert row is not None
    chunk_id, text = str(row[0]), str(row[1])
    end = min(80, len(text))
    ev = span_evidence(snap_late, chunk_id, 0, end)
    assert ev.span_sha256 is not None
    claim = Claim(agent="Bull", text="The filing discusses results of operations.", evidence=ev)
    assert verify(claim, snap_late).verified is True
    future = verify(claim, snap_early)
    assert future.verified is False
    assert future.reason is not None and "FUTURE_DOC_SPAN" in future.reason
    early_ev = span_evidence(snap_early, chunk_id, 0, end)
    assert verify(claim.model_copy(update={"evidence": early_ev}), snap_early).verified is False


def test_debate_deterministic_hash(snap_early: snapshot.Snapshot, tmp_path: Path) -> None:
    v4 = tmp_path / "v4.sqlite"
    first = run_debate(snap_early, "BTC-USD", 20, persist=True, v4_path=v4)
    second = run_debate(snap_early, "BTC-USD", 20, persist=True, v4_path=v4)
    expected = debate_id_for(snap_early.hash, "BTC-USD", 20)
    assert first.debate_id == second.debate_id == expected
    assert first.pooled_prob == pytest.approx(second.pooled_prob, abs=1e-12)
    assert first.model_dump() == second.model_dump()
    assert {view.agent for view in first.views} == set(AGENT_NAMES)
    assert sum(first.weights.values()) == pytest.approx(1.0, abs=1e-12)
    assert all(claim.verified for claim in first.claims)
    assert first.kelly_capped <= 0.25
    assert first.debate_id != debate_id_for(snap_early.hash, "AAPL", 20)
    assert first.debate_id != debate_id_for(snap_early.hash, "BTC-USD", 5)


def test_log_pool_identical_agents_and_weight_norm(
    snap_early: snapshot.Snapshot, tmp_path: Path
) -> None:
    probs = {"a": 0.73, "b": 0.73, "c": 0.73}
    weights = {"a": 0.2, "b": 0.3, "c": 0.5}
    assert log_pool(probs, weights) == pytest.approx(0.73, abs=1e-12)
    empty = tmp_path / "empty.sqlite"
    uniform = hedge_weights(snap_early.as_of, ["a", "b", "c"], v4_path=empty)
    assert sum(uniform.values()) == pytest.approx(1.0)
    assert uniform == pytest.approx({"a": 1 / 3, "b": 1 / 3, "c": 1 / 3})
    result = run_debate(snap_early, "BTC-USD", 20, persist=False, v4_path=empty)
    assert sum(result.weights.values()) == pytest.approx(1.0)
    assert min(result.weights.values()) >= 0.0
