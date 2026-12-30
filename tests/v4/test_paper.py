from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from arthaquant import config
from arthaquant.governance.ledger import AuditLedger, PolicyViolation
from arthaquant.hashing import canonical_json, sha256_json
from arthaquant.jail import registry
from arthaquant.paper import (
    GitState,
    ReceiptComponents,
    book,
    book_state,
    killswitch,
    receipts,
)
from arthaquant.pit import leakage, snapshot
from arthaquant.pit.artifacts import Certificate

AS_OF_END = datetime(2022, 1, 2, tzinfo=UTC)
DECIDE = datetime(2020, 3, 10, 21, 0, tzinfo=UTC)
NEXT_TICK = datetime(2020, 3, 11, 21, 0, tzinfo=UTC)
FAKE_SHA = "a" * 40
_SNAP_META: dict[str, tuple[str, dict[str, float]]] = {}


def _meta() -> tuple[str, dict[str, float]]:
    if "v" not in _SNAP_META:
        with snapshot.freeze(AS_OF_END) as snap:
            _SNAP_META["v"] = (snap.hash, dict(snap.quality_mix))
    return _SNAP_META["v"]


def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, GitState]:
    v4, ledger = tmp_path / "v4.sqlite", tmp_path / "ledger.sqlite"
    state = GitState(sha=FAKE_SHA, clean=True)
    monkeypatch.setattr(receipts, "git_state", lambda root=None: state)
    return v4, ledger, state


def _components(
    cert_hash: str,
    trial_id: str,
    snap_hash: str,
    git_sha: str = FAKE_SHA,
    weights: dict[str, float] | None = None,
    kill_rules: dict[str, float] | None = None,
) -> ReceiptComponents:
    return ReceiptComponents(
        git_sha=git_sha,
        snapshot_hash=snap_hash,
        ast_sha256=sha256_json({"dsl": "test"}),
        cert_hash=cert_hash,
        trial_id=trial_id,
        dsr=0.97,
        pbo=0.10,
        rc_p=0.03,
        agenteval_report_sha256=sha256_json({"agenteval": "passed"}),
        agenteval_passed=True,
        wargame_survival_at_limit=0.95,
        target_weights=weights if weights is not None else {"AAPL": 0.5, "MSFT": 0.5},
        kill_rules=kill_rules if kill_rules is not None else {
            "max_drawdown": 0.2, "cusum_threshold": 5.0, "cusum_slack": 0.5,
            "max_stale_sessions": 2.0,
        },
        as_of=AS_OF_END.isoformat(),
    )


def _proposed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, weights: dict[str, float] | None = None
) -> tuple[Path, Path, str, ReceiptComponents, GitState]:
    v4, ledger, state = _env(tmp_path, monkeypatch)
    snap_hash, mix = _meta()
    ast_sha = sha256_json({"dsl": "test"})
    cert = Certificate(
        subject_sha256=ast_sha, snapshot_hash=snap_hash, as_of_end=AS_OF_END,
        n_probes=2, seed=42, families={"truncation": True, "execution_timing": True},
        canary_detected=True, quality_mix=mix, revision_flips=0,
        verdict="ZERO_LEAKAGE_DETECTED", first_violation=None,
    )
    cert_hash = leakage.persist_certificate(cert, v4_path=v4, ledger_path=ledger)
    trial_id = sha256_json({"ast_sha256": ast_sha, "snapshot_hash": snap_hash})
    findings = [
        {"gate": "G3", "cause": "OVERFIT", "passed": True, "value": 0.10,
         "threshold": 0.30, "detail": "pbo"},
        {"gate": "G4", "cause": "OVERFIT", "passed": True, "value": 0.97,
         "threshold": 0.95, "detail": "dsr"},
        {"gate": "G5", "cause": "DATA_SNOOPING", "passed": True, "value": 0.03,
         "threshold": 0.05, "detail": "rc"},
    ]
    registry.save_trial({
        "trial_id": trial_id, "family": "promotion", "dsl_text": "test",
        "ast_sha256": ast_sha, "snapshot_hash": snap_hash, "cert_hash": cert_hash,
        "created_at": registry.now_iso(), "metrics_json": "{}", "verdict": "PROMOTED",
        "autopsy_json": canonical_json({"primary_cause": "NONE", "findings": findings,
                                        "markdown": ""}),
        "oos_returns_path": "",
    }, path=v4)
    comp = _components(cert_hash, trial_id, snap_hash, weights=weights)
    receipt_hash = receipts.propose("promotion", comp, v4_path=v4, ledger_path=ledger)
    return v4, ledger, receipt_hash, comp, state


def _approved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, weights: dict[str, float] | None = None
) -> tuple[Path, Path, str]:
    v4, ledger, receipt_hash, _comp, _state = _proposed(tmp_path, monkeypatch, weights=weights)
    receipts.approve_exact(receipt_hash, "pm", receipt_hash, v4_path=v4, ledger_path=ledger)
    return v4, ledger, receipt_hash


def test_receipt_approve_exact_wrong_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v4, ledger, receipt_hash, comp, _state = _proposed(tmp_path, monkeypatch)
    with pytest.raises(PolicyViolation):
        receipts.approve_exact(
            receipt_hash, "pm", receipt_hash[:-1] + "0", v4_path=v4, ledger_path=ledger
        )
    assert receipts.get_receipt(receipt_hash, v4_path=v4)["status"] == "PROPOSED"
    receipts.approve_exact(receipt_hash, "pm", receipt_hash, v4_path=v4, ledger_path=ledger)
    row = receipts.get_receipt(receipt_hash, v4_path=v4)
    assert row["status"] == "APPROVED"
    assert row["approved_by"] == "pm"
    assert receipts.verify_receipt(receipt_hash, v4_path=v4, ledger_path=ledger)
    assert AuditLedger(ledger).verify_chain()
    assert comp.git_sha == FAKE_SHA


def test_receipt_dirty_tree_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    v4, ledger, _receipt_hash, comp, _state = _proposed(tmp_path, monkeypatch)
    dirty = GitState(sha=comp.git_sha, clean=False)
    monkeypatch.setattr(receipts, "git_state", lambda root=None: dirty)
    with pytest.raises(PolicyViolation):
        receipts.propose("promotion", comp, v4_path=v4, ledger_path=ledger)
    clean = GitState(sha=comp.git_sha, clean=True)
    monkeypatch.setattr(receipts, "git_state", lambda root=None: clean)
    fresh = _proposed(tmp_path / "fresh", monkeypatch)
    v4b, ledgerb, receipt_hash, _comp, _st = fresh
    monkeypatch.setattr(
        receipts, "git_state", lambda root=None: GitState(sha=FAKE_SHA, clean=False)
    )
    with pytest.raises(PolicyViolation):
        receipts.approve_exact(
            receipt_hash, "pm", receipt_hash, v4_path=v4b, ledger_path=ledgerb
        )


def test_rebalance_without_receipt_policy_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v4, ledger, receipt_hash, _comp, _state = _proposed(tmp_path, monkeypatch)
    with pytest.raises(PolicyViolation):
        book.rebalance(
            as_of=DECIDE, target_weights={"AAPL": 1.0}, receipt_hash="deadbeef",
            v4_path=v4, ledger_path=ledger,
        )
    with pytest.raises(PolicyViolation):
        book.rebalance(
            as_of=DECIDE, target_weights={"AAPL": 0.5, "MSFT": 0.5},
            receipt_hash=receipt_hash, v4_path=v4, ledger_path=ledger,
        )


def test_tick_idempotent_and_fill_next_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v4, ledger, receipt_hash = _approved(tmp_path, monkeypatch)
    book.rebalance(
        as_of=DECIDE, target_weights={"AAPL": 0.5, "MSFT": 0.5},
        receipt_hash=receipt_hash, v4_path=v4, ledger_path=ledger,
    )
    same_day = book.tick(DECIDE, v4_path=v4, ledger_path=ledger)
    assert same_day.fills == []
    first = book.tick(NEXT_TICK, v4_path=v4, ledger_path=ledger)
    assert len(first.fills) == 2
    with snapshot.freeze(NEXT_TICK) as snap:
        bars = snapshot.bars_tr(snap, ["AAPL", "MSFT"])
    expected = {
        str(r.ticker): float(r.open)
        for r in bars[bars["session_date"] == date(2020, 3, 11)].itertuples(index=False)
    }
    for fill in first.fills:
        assert fill.fill_price == pytest.approx(expected[fill.ticker])
        assert datetime.fromisoformat(fill.fill_event_time) > DECIDE
        assert fill.cost_bps == config.TRANSACTION_COST_BPS
    assert first.nav < 1.0
    assert first.gross > 0.0
    events_before = AuditLedger(ledger).events()
    second = book.tick(NEXT_TICK, v4_path=v4, ledger_path=ledger)
    assert second.model_dump() == first.model_dump()
    assert len(AuditLedger(ledger).events()) == len(events_before)
    state = book_state(v4_path=v4)
    assert len([o for o in state["orders"] if o["status"] == "FILLED"]) == 2
    assert len(state["positions"]) == 2
    assert AuditLedger(ledger).verify_chain()


def test_cusum_triggers_and_halts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calm = [0.004] * 20
    decay = calm + [-0.015] * 10
    assert not killswitch.cusum_alpha_decay(calm).triggered
    result = killswitch.cusum_alpha_decay(decay, threshold=4.0)
    assert result.triggered
    assert result.statistic >= 4.0
    assert killswitch.max_drawdown([1.0, 0.9, 0.7, 0.8]) == pytest.approx(0.30)
    v4, ledger, receipt_hash = _approved(tmp_path, monkeypatch)
    book.rebalance(
        as_of=DECIDE, target_weights={"AAPL": 0.5, "MSFT": 0.5},
        receipt_hash=receipt_hash, v4_path=v4, ledger_path=ledger,
    )
    navs = [1.0, 0.999, 0.997, 0.992, 0.985, 0.976]
    events = killswitch.enforce(
        NEXT_TICK, navs, decay, {"cusum_threshold": 4.0},
        v4_path=v4, ledger_path=ledger,
    )
    assert any(e.rule == "CUSUM" for e in events)
    assert killswitch.book_status(v4_path=v4) == "HALTED"
    halted = book.tick(NEXT_TICK, v4_path=v4, ledger_path=ledger)
    assert halted.status == "HALTED"
    assert halted.fills == []
    assert all(o["status"] == "PENDING" for o in book_state(v4_path=v4)["orders"])
    assert AuditLedger(ledger).verify_chain()


def test_stale_refuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    v4, ledger, _receipt_hash = _approved(tmp_path, monkeypatch)
    with pytest.raises(PolicyViolation):
        book.tick(datetime(2022, 6, 1, tzinfo=UTC), v4_path=v4, ledger_path=ledger)
    events = killswitch.events(v4)
    assert any(e.rule == "STALE" for e in events)
    assert killswitch.book_status(v4_path=v4) == "HALTED"
    assert AuditLedger(ledger).verify_chain()
