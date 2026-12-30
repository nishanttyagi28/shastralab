from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from shastralab.governance.ledger import AuditLedger
from shastralab.pit import leakage

AS_OF_END = datetime(2022, 1, 2, tzinfo=UTC)


def _audit(name: str) -> leakage.Certificate:
    signal = leakage.BUILTIN_SIGNALS[name]
    return leakage.audit(signal, leakage.signal_sha256(signal), AS_OF_END)


@pytest.fixture(scope="module")
def momentum_cert() -> leakage.Certificate:
    return _audit("momentum_20")


@pytest.fixture(scope="module")
def centered_cert() -> leakage.Certificate:
    return _audit("centered_sma")


@pytest.fixture(scope="module")
def global_cert() -> leakage.Certificate:
    return _audit("global_zscore")


@pytest.fixture(scope="module")
def adjclose_cert() -> leakage.Certificate:
    return _audit("naive_adjclose_momentum")


def test_auditor_passes_causal_momentum(momentum_cert: leakage.Certificate) -> None:
    assert momentum_cert.verdict == "ZERO_LEAKAGE_DETECTED"
    assert momentum_cert.canary_detected is True
    assert all(momentum_cert.families.values())
    assert momentum_cert.first_violation is None
    assert momentum_cert.n_probes == 24
    assert abs(sum(momentum_cert.quality_mix.values()) - 1.0) < 1e-9
    assert momentum_cert.revision_flips > 0


def test_auditor_catches_centered_sma(centered_cert: leakage.Certificate) -> None:
    assert centered_cert.verdict == "LEAKAGE_DETECTED"
    assert centered_cert.canary_detected is True
    assert centered_cert.first_violation is not None
    assert centered_cert.first_violation.first_bad_key
    assert not all(centered_cert.families.values())


def test_auditor_catches_global_zscore(global_cert: leakage.Certificate) -> None:
    assert global_cert.verdict == "LEAKAGE_DETECTED"
    assert global_cert.canary_detected is True
    assert global_cert.first_violation is not None
    assert global_cert.first_violation.first_bad_key
    assert not all(global_cert.families.values())


def test_auditor_catches_adjclose(adjclose_cert: leakage.Certificate) -> None:
    assert adjclose_cert.verdict == "LEAKAGE_DETECTED"
    assert adjclose_cert.canary_detected is True
    violation = adjclose_cert.first_violation
    assert violation is not None
    assert violation.first_bad_key is not None
    assert "AAPL" in violation.first_bad_key
    assert violation.max_abs_diff > 0


def test_canary_invalidates_blind_auditor(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_suite(*args: object, **kwargs: object) -> tuple[dict[str, bool], None]:
        return {"truncation": True, "future_scale": True, "execution_timing": True}, None

    monkeypatch.setattr(leakage, "_probe_suite", fake_suite)
    signal = leakage.momentum_20
    cert = leakage.audit(signal, leakage.signal_sha256(signal), AS_OF_END)
    assert cert.canary_detected is False
    assert cert.verdict == "INVALID_AUDITOR"


def test_certificate_ledger_tamper_detected(
    tmp_path: Path, momentum_cert: leakage.Certificate
) -> None:
    v4_path = tmp_path / "v4.sqlite"
    ledger_path = tmp_path / "audit_ledger.sqlite"
    cert_hash = leakage.persist_certificate(
        momentum_cert, v4_path=v4_path, ledger_path=ledger_path
    )
    assert leakage.verify_certificate(cert_hash, v4_path=v4_path, ledger_path=ledger_path)
    assert AuditLedger(ledger_path).verify_chain() is True
    seq = leakage.certificate_ledger_seq(cert_hash, v4_path=v4_path)
    assert seq is not None and seq >= 1
    events = AuditLedger(ledger_path).events()
    assert any(ev.seq == seq and ev.payload.get("cert_hash") == cert_hash for ev in events)
    conn = sqlite3.connect(v4_path)
    conn.execute(
        "UPDATE leakage_certs SET body_json = replace(body_json, ?, ?) WHERE cert_hash = ?",
        ("ZERO_LEAKAGE_DETECTED", "LEAKAGE_DETECTED", cert_hash),
    )
    conn.commit()
    conn.close()
    assert leakage.verify_certificate(cert_hash, v4_path=v4_path, ledger_path=ledger_path) is False
