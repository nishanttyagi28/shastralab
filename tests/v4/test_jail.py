from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shastralab.jail import (
    benchmark_returns,
    evaluate,
    gate_g4,
    hansen_spa,
    registry,
    whites_reality_check,
)
from shastralab.pit import snapshot

AS_OF_END = datetime(2022, 1, 2, tzinfo=UTC)
MOMENTUM = """universe: AAPL, MSFT, SPY, RELIANCE.NS
signal: ret(close, 20)
long: ret(close, 20) > 0
short: ret(close, 20) < 0
size: equal
rebalance: weekly"""
DAILY_REVERSAL = """universe: AAPL, MSFT, SPY, RELIANCE.NS
signal: ret(close, 1)
long: ret(close, 1) < -0.005
short: ret(close, 1) > 0.005
size: equal
rebalance: daily"""


def _bench() -> pd.Series:
    with snapshot.freeze(AS_OF_END) as snap:
        bars = snapshot.bars_tr(snap, ["AAPL", "MSFT", "SPY", "RELIANCE.NS"])
    return benchmark_returns(bars)


def test_reality_check_noise_family_not_significant() -> None:
    bench = _bench().to_numpy(dtype=float)
    rng = np.random.default_rng(7)
    signs = rng.choice([-1.0, 1.0], size=(len(bench), 8))
    excess = signs * bench[:, None]
    p = whites_reality_check(excess, n_boot=1000)
    spa = hansen_spa(excess, n_boot=500)
    assert 0.0 < p <= 1.0
    assert p > 0.05
    assert 0.0 < spa <= 1.0


def test_reality_check_detects_true_drift() -> None:
    bench = _bench().to_numpy(dtype=float)
    strategy = bench + 5e-4
    excess = (strategy - bench).reshape(-1, 1)
    assert float(np.mean(excess)) == pytest.approx(5e-4)
    p = whites_reality_check(excess, n_boot=1000)
    assert p <= 0.05
    assert hansen_spa(excess, n_boot=500) <= 0.05


def test_dsr_falls_with_trials(tmp_path: Path) -> None:
    returns = _bench()
    v4 = tmp_path / "v4.sqlite"
    family = "dsr_ladder"
    before = gate_g4(returns, 1).value
    for i in range(5):
        registry.save_trial({
            "trial_id": f"t{i}", "family": family, "dsl_text": "x",
            "ast_sha256": f"ast{i}", "snapshot_hash": "snap", "cert_hash": None,
            "created_at": registry.now_iso(), "metrics_json": "{}", "verdict": "JAILED",
            "autopsy_json": "{}", "oos_returns_path": "",
        }, path=v4)
    n = registry.n_trials(family, path=v4)
    assert n == 5
    after = gate_g4(returns, n + 1).value
    assert after < before


def test_jail_cost_stress_kills_daily_reversal(tmp_path: Path) -> None:
    v4 = tmp_path / "v4.sqlite"
    ledger = tmp_path / "ledger.sqlite"
    with snapshot.freeze(AS_OF_END) as snap:
        report = evaluate(
            snap, DAILY_REVERSAL, "cost_fragile", n_probes=2, n_boot=100,
            v4_path=v4, ledger_path=ledger,
        )
    assert len(report.gates) == 8
    by_gate = {g.gate: g for g in report.gates}
    assert by_gate["G0"].passed is True
    assert by_gate["G1"].passed is True
    assert by_gate["G6"].passed is False
    assert by_gate["G6"].value < 0.0
    assert report.metrics["stress_sharpe"] < 0.0
    assert report.verdict == "JAILED"
    assert report.autopsy.primary_cause != "NONE"
    assert all(np.isfinite(g.value) for g in report.gates)
    assert Path(report.oos_returns_path).exists()
    assert registry.n_trials("cost_fragile", path=v4) == 1


def test_trial_idempotent_by_ast_and_snapshot(tmp_path: Path) -> None:
    v4 = tmp_path / "v4.sqlite"
    ledger = tmp_path / "ledger.sqlite"
    sparse_text = MOMENTUM.replace(", ", ",").replace("\n", "\n\n")
    with snapshot.freeze(AS_OF_END) as snap:
        first = evaluate(
            snap, MOMENTUM, "idempotent", n_probes=2, n_boot=100,
            v4_path=v4, ledger_path=ledger,
        )
        second = evaluate(
            snap, sparse_text, "idempotent", n_probes=2, n_boot=100,
            v4_path=v4, ledger_path=ledger,
        )
    assert first.trial_id == second.trial_id
    assert first.ast_sha256 == second.ast_sha256
    assert first.snapshot_hash == second.snapshot_hash
    assert [g.model_dump() for g in first.gates] == [g.model_dump() for g in second.gates]
    assert first.oos_returns_path == second.oos_returns_path
    assert first.created_at == second.created_at
    assert registry.n_trials("idempotent", path=v4) == 1
    assert len(registry.list_trials("idempotent", path=v4)) == 1
    assert second.dsl_text == MOMENTUM
