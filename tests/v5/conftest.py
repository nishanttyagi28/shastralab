from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shastralab.hashing import canonical_json, sha256_json
from shastralab.jail import registry
from shastralab.paper import ReceiptComponents, receipts
from shastralab.pit import leakage, snapshot
from shastralab.pit.artifacts import Certificate
from shastralab.strategy import StrategySpec, strategy_sha256
from tests.v4.conftest import _block_network, pit_store  # noqa: F401
from tests.v4.test_paper import _components, _env

STRATEGY_CERT_AS_OF = datetime(2021, 5, 28, 22, 0, tzinfo=UTC)


@pytest.fixture(scope="session")
def synth_returns() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    vol = np.where(np.arange(300) < 150, 0.008, 0.02)
    x = rng.normal(size=(300, 8)) * vol[:, None] + rng.normal(0, 0.01, (300, 1))
    idx = pd.bdate_range("2020-01-01", periods=300)
    return pd.DataFrame(x, index=idx, columns=[f"T{i}" for i in range(8)])


@pytest.fixture(scope="session")
def synth_sectors() -> dict[str, str]:
    return {f"T{i}": ("A" if i % 2 == 0 else "B") for i in range(8)}


@pytest.fixture
def approve_strategy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[StrategySpec, dict[str, float] | None], tuple[Path, Path, str]]:
    def approve(
        spec: StrategySpec, kill_rules: dict[str, float] | None = None
    ) -> tuple[Path, Path, str]:
        v4, ledger, _state = _env(tmp_path, monkeypatch)
        with snapshot.freeze(STRATEGY_CERT_AS_OF) as snap:
            snap_hash, mix = snap.hash, dict(snap.quality_mix)
        ast_sha = strategy_sha256(spec)
        cert = Certificate(
            subject_sha256=ast_sha,
            snapshot_hash=snap_hash,
            as_of_end=STRATEGY_CERT_AS_OF,
            n_probes=2,
            seed=42,
            families={"truncation": True, "execution_timing": True},
            canary_detected=True,
            quality_mix=mix,
            revision_flips=0,
            verdict="ZERO_LEAKAGE_DETECTED",
            first_violation=None,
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
            "autopsy_json": canonical_json({
                "primary_cause": "NONE", "findings": findings, "markdown": "",
            }),
            "oos_returns_path": "",
        }, path=v4)
        base = _components(cert_hash, trial_id, snap_hash, kill_rules=kill_rules)
        comp = ReceiptComponents.model_validate({
            **base.model_dump(),
            "ast_sha256": ast_sha,
            "target_weights": {},
            "target_weights_sha256": "",
            "as_of": STRATEGY_CERT_AS_OF.isoformat(),
        })
        receipt_hash = receipts.propose(
            "strategy", comp, v4_path=v4, ledger_path=ledger
        )
        receipts.approve_exact(
            receipt_hash, "pm", receipt_hash, v4_path=v4, ledger_path=ledger
        )
        return v4, ledger, receipt_hash

    return approve
