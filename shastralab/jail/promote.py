"""Promote v5 strategies through the same Overfit Jail gates and trial registry."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from shastralab import config
from shastralab.hashing import canonical_json
from shastralab.jail import (
    TrialReport,
    _load_report,
    _row,
    build_autopsy,
    gate_g0,
    gate_g1,
    gate_g2,
    gate_g3,
    gate_g4,
    gate_g5,
    gate_g6,
    gate_g7,
    registry,
)
from shastralab.pit import leakage
from shastralab.pit.snapshot import Snapshot, bars_tr
from shastralab.quant.execution import V5_COSTS, ExecutionConfig
from shastralab.quant.stats import sharpe_ratio
from shastralab.quant.walkforward import walk_forward_evaluate
from shastralab.strategy import (
    StrategySpec,
    backtest_spec,
    build_strategy,
    leakage_signal,
    strategy_sha256,
)


def _variants(
    bars: pd.DataFrame, spec: StrategySpec, base: pd.Series
) -> pd.DataFrame:
    if spec.name != "regime_neutral":
        return pd.DataFrame(index=base.index)
    out: dict[str, pd.Series] = {}
    for factor in (0.75, 1.25):
        aversion = min(100.0, spec.optimizer.risk_aversion * factor)
        optimizer = spec.optimizer.model_copy(update={"risk_aversion": aversion})
        candidate = StrategySpec(
            name=spec.name,
            sectors=dict(spec.sectors),
            optimizer=optimizer,
            rebalance_every=spec.rebalance_every,
        )
        result = backtest_spec(bars, candidate)
        out[f"ra={aversion:g}"] = result.net_returns.iloc[spec.warmup:]
    return pd.DataFrame(out)


def _stress_returns(
    bars: pd.DataFrame, spec: StrategySpec, mult: float
) -> pd.Series:
    model = replace(
        V5_COSTS,
        cost_bps=V5_COSTS.cost_bps * mult,
        slippage_bps=V5_COSTS.slippage_bps * mult,
        bid_ask_bps=V5_COSTS.bid_ask_bps * mult,
        volume_impact_bps=V5_COSTS.volume_impact_bps * mult,
    )
    result = backtest_spec(bars, spec, config=ExecutionConfig(cost_model=model))
    return result.net_returns.iloc[spec.warmup:]


def _excess_returns(base: pd.Series, family: str, v4_path: Path | None) -> pd.DataFrame:
    series = [base] + [
        returns for _trial_id, returns in registry.list_oos_returns(family, v4_path)
    ]
    frame = pd.concat(
        {str(i): item for i, item in enumerate(series)}, axis=1
    ).sort_index()
    return frame.fillna(0.0)


def evaluate_strategy(
    snap: Snapshot,
    spec: StrategySpec,
    family: str = "v5",
    *,
    n_probes: int = 2,
    n_boot: int = 500,
    v4_path: Path | None = None,
    ledger_path: Path | None = None,
) -> TrialReport:
    sha = strategy_sha256(spec)
    existing = registry.find_trial(sha, snap.hash, path=v4_path)
    if existing is not None:
        return _load_report(existing)
    bars = bars_tr(snap, spec.tickers)
    result = backtest_spec(bars, spec)
    base = result.net_returns.iloc[spec.warmup:]
    if len(base) < 12:
        raise ValueError("at least 12 out-of-sample returns are required")
    cert = leakage.audit(
        leakage_signal(
            build_strategy(spec),
            spec.tickers,
            warmup=spec.warmup,
            rebalance_every=max(spec.rebalance_every, 63),
        ),
        sha,
        snap.as_of,
        n_probes=n_probes,
        tol=1e-6,
    )
    cert_hash = leakage.persist_certificate(
        cert, v4_path=v4_path, ledger_path=ledger_path
    )
    variants = _variants(bars, spec, base)
    stress = _stress_returns(bars, spec, config.JAIL_COST_STRESS_MULT)
    excess = _excess_returns(base, family, v4_path).to_numpy(dtype=float)
    n_trials = registry.n_trials(family, path=v4_path) + 1
    base_sharpe = float(sharpe_ratio(base))
    gates = [
        gate_g0(cert),
        gate_g1(base, len(result.fills)),
        gate_g2(base),
        gate_g3(base, variants),
        gate_g4(base, n_trials),
        gate_g5(excess, n_boot),
        gate_g6(stress),
        gate_g7(variants, base_sharpe),
    ]
    wf_sharpe = 0.0
    if len(base) >= 60:
        wf = walk_forward_evaluate(base, n_splits=3)
        wf_sharpe = float(sharpe_ratio(wf.oos_returns))
    changes = int((result.weights.diff().abs() > 1e-12).sum().sum())
    metrics = {
        "base_sharpe": base_sharpe,
        "stress_sharpe": float(sharpe_ratio(stress)),
        "n_oos_bars": float(len(base)),
        "position_changes": float(changes),
        "wf_oos_sharpe": wf_sharpe,
    }
    trial_id = registry.trial_id_for(sha, snap.hash)
    oos_path = registry.write_oos_returns(trial_id, base, path=v4_path)
    report = TrialReport(
        trial_id=trial_id,
        family=family,
        dsl_text=canonical_json(spec.model_dump(mode="json")),
        ast_sha256=sha,
        snapshot_hash=snap.hash,
        cert_hash=cert_hash,
        created_at=registry.now_iso(),
        metrics=metrics,
        gates=gates,
        verdict="PROMOTED" if all(gate.passed for gate in gates) else "JAILED",
        autopsy=build_autopsy(gates),
        oos_returns_path=oos_path,
    )
    saved = registry.save_trial(_row(report), path=v4_path)
    return _load_report(saved)


__all__ = ["evaluate_strategy"]
