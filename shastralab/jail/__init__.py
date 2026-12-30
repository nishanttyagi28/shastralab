"""Overfit Jail: 8 gates, trial registry, White RC, parameter fragility and autopsy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel

from shastralab import config
from shastralab.dsl import make_signal_fn, parse, run_strategy
from shastralab.dsl.ast import Call, Number, Strategy, VolTargetSizing
from shastralab.dsl.ops import OPS
from shastralab.hashing import canonical_json, sha256_json
from shastralab.jail import autopsy, gates, reality_check, registry
from shastralab.jail.autopsy import Autopsy, AutopsyFinding, build_autopsy
from shastralab.jail.gates import (
    GateResult,
    TrialReport,
    gate_g0,
    gate_g1,
    gate_g2,
    gate_g3,
    gate_g4,
    gate_g5,
    gate_g6,
    gate_g7,
)
from shastralab.jail.reality_check import hansen_spa, whites_reality_check
from shastralab.pit import leakage
from shastralab.pit.snapshot import Snapshot, bars_tr
from shastralab.quant.backtest import CostModel
from shastralab.quant.stats import sharpe_ratio


def portfolio_returns(positions: pd.DataFrame, bars: pd.DataFrame,
                      cost_mult: float = 1.0) -> pd.Series:
    """Equal-weight multi-asset net returns; position[t] is held during session t."""
    if positions.empty or bars.empty:
        return pd.Series(dtype=float, name="return")
    px = bars.pivot_table(index="session_date", columns="ticker", values="close_tr",
                          aggfunc="last").sort_index()
    pos = positions.pivot_table(index="session_date", columns="ticker", values="position",
                                aggfunc="last").sort_index()
    px = px.reindex(columns=pos.columns)
    pos = pos.reindex(px.index).fillna(0.0)
    turnover = pos.diff().abs()
    turnover.iloc[0] = pos.iloc[0].abs()
    model = CostModel()
    rate = (model.cost_bps + model.slippage_bps + model.bid_ask_bps) / 1e4 * cost_mult
    net = pos * px.pct_change().fillna(0.0) - turnover * rate
    return net.mean(axis=1).rename("return")


def benchmark_returns(bars: pd.DataFrame) -> pd.Series:
    px = bars.pivot_table(index="session_date", columns="ticker", values="close_tr",
                          aggfunc="last").sort_index()
    return px.pct_change().fillna(0.0).mean(axis=1).rename("bench")


def position_changes(positions: pd.DataFrame) -> int:
    if positions.empty:
        return 0
    ordered = positions.sort_values(["ticker", "session_date"])
    diff = ordered.groupby("ticker", sort=False)["position"].diff().abs()
    return int((diff > 1e-12).sum())


def _map_variant(node: object, state: list[int], target: int, factor: float,
                 window: bool = False) -> object:
    if isinstance(node, Number):
        idx, state[0] = state[0], state[0] + 1
        if idx != target:
            return node
        state[1] = 1
        value = float(int(round(node.value * factor))) if window else node.value * factor
        if value == node.value or (window and not 1 <= value <= 756) or value == 0.0:
            state[2] = 1
        return node.model_copy(update={"value": value})
    if isinstance(node, VolTargetSizing):
        idx, state[0] = state[0], state[0] + 1
        if idx == target:
            state[1] = 1
            return node.model_copy(update={"target": node.target * factor})
        return node
    if isinstance(node, Call):
        kinds = OPS[node.op].kinds if node.op in OPS else ()
        args = tuple(_map_variant(a, state, target, factor,
                                  i < len(kinds) and kinds[i] == "window")
                     for i, a in enumerate(node.args))
        return node.model_copy(update={"args": args})
    if isinstance(node, BaseModel):
        updates = {n: _map_variant(getattr(node, n), state, target, factor)
                   for n in type(node).model_fields}
        updates = {k: v for k, v in updates.items() if v is not getattr(node, k)}
        return node.model_copy(update=updates) if updates else node
    if isinstance(node, tuple):
        return tuple(_map_variant(v, state, target, factor) for v in node)
    return node


def variant_strategies(strategy: Strategy, limit: int = 32) -> list[Strategy]:
    state = [0, 0, 0]
    _map_variant(strategy, state, -1, 1.0)
    seen = {canonical_json(strategy.model_dump(mode="json"))}
    out: list[Strategy] = []
    for slot in range(state[0]):
        for factor in (1.25, 0.75):
            if len(out) >= limit:
                return out
            st = [0, 0, 0]
            cand = _map_variant(strategy, st, slot, factor)
            if not isinstance(cand, Strategy) or st[2] or not st[1]:
                continue
            key = canonical_json(cand.model_dump(mode="json"))
            if key not in seen:
                seen.add(key)
                out.append(cand)
    return out


def variant_returns(snap: Snapshot, strategy: Strategy, bars: pd.DataFrame,
                    limit: int = 32) -> pd.DataFrame:
    cols: dict[str, pd.Series] = {}
    for i, var in enumerate(variant_strategies(strategy, limit)):
        try:
            cols[f"v{i}"] = portfolio_returns(run_strategy(snap, var), bars)
        except (ValueError, RuntimeError):
            continue
    return pd.DataFrame(cols) if cols else pd.DataFrame(index=pd.Index([], name="session_date"))


def _family_excess(base: pd.Series, bars: pd.DataFrame, family: str,
                   v4_path: Path | None) -> np.ndarray:
    bench = benchmark_returns(bars)
    series = [base] + [s for _tid, s in registry.list_oos_returns(family, v4_path)]
    frame = pd.concat({str(i): s for i, s in enumerate(series)}, axis=1).sort_index()
    bench_aligned = bench.reindex(frame.index).fillna(0.0)
    return frame.fillna(0.0).sub(bench_aligned, axis=0).to_numpy(dtype=float)


def _run_gates(snap: Snapshot, strategy: Strategy, ast_sha: str, base: pd.Series,
               bars: pd.DataFrame, variants: pd.DataFrame, family: str, n_trials: int,
               n_probes: int, n_boot: int, v4_path: Path | None,
               ledger_path: Path | None) -> tuple[list[GateResult], str, dict[str, float]]:
    cert = leakage.audit(make_signal_fn(strategy, snap), ast_sha, snap.as_of,
                         n_probes=n_probes)
    cert_hash = leakage.persist_certificate(cert, v4_path=v4_path, ledger_path=ledger_path)
    positions = run_strategy(snap, strategy)
    changes = position_changes(positions)
    stress = portfolio_returns(positions, bars, config.JAIL_COST_STRESS_MULT)
    excess = _family_excess(base, bars, family, v4_path)
    gates_list = [gate_g0(cert), gate_g1(base, changes), gate_g2(base),
                  gate_g3(base, variants), gate_g4(base, n_trials),
                  gate_g5(excess, n_boot), gate_g6(stress),
                  gate_g7(variants, sharpe_ratio(base))]
    metrics = {"base_sharpe": float(sharpe_ratio(base)),
               "stress_sharpe": float(sharpe_ratio(stress)),
               "n_oos_bars": float(len(base)), "position_changes": float(changes)}
    return gates_list, cert_hash, metrics


def _row(report: TrialReport) -> dict[str, Any]:
    return {
        "trial_id": report.trial_id, "family": report.family, "dsl_text": report.dsl_text,
        "ast_sha256": report.ast_sha256, "snapshot_hash": report.snapshot_hash,
        "cert_hash": report.cert_hash, "created_at": report.created_at,
        "metrics_json": canonical_json(report.metrics), "verdict": report.verdict,
        "autopsy_json": canonical_json(report.autopsy.model_dump(mode="json")),
        "oos_returns_path": report.oos_returns_path,
    }


def _load_report(row: dict[str, Any]) -> TrialReport:
    aut = Autopsy.model_validate(json.loads(str(row["autopsy_json"])))
    gs = [GateResult(gate=f.gate, passed=f.passed, value=f.value, threshold=f.threshold,
                     detail=f.detail) for f in aut.findings]
    return TrialReport(
        trial_id=str(row["trial_id"]), family=str(row["family"]),
        dsl_text=str(row["dsl_text"]), ast_sha256=str(row["ast_sha256"]),
        snapshot_hash=str(row["snapshot_hash"]), cert_hash=row["cert_hash"],
        created_at=str(row["created_at"]), metrics=json.loads(str(row["metrics_json"])),
        gates=gs, verdict=row["verdict"], autopsy=aut,
        oos_returns_path=str(row["oos_returns_path"]))


def evaluate(
    snap: Snapshot, dsl_text: str, family: str, *, n_probes: int = 8, n_boot: int = 500,
    v4_path: Path | None = None, ledger_path: Path | None = None,
) -> TrialReport:
    strategy = parse(dsl_text)
    ast_sha = sha256_json(strategy.model_dump(mode="json"))
    existing = registry.find_trial(ast_sha, snap.hash, path=v4_path)
    if existing is not None:
        return _load_report(existing)
    bars = bars_tr(snap, strategy.universe)
    base = portfolio_returns(run_strategy(snap, strategy), bars)
    variants = variant_returns(snap, strategy, bars)
    n_trials = registry.n_trials(family, path=v4_path) + 1
    gs, cert_hash, metrics = _run_gates(
        snap, strategy, ast_sha, base, bars, variants, family, n_trials, n_probes, n_boot,
        v4_path, ledger_path)
    trial_id = registry.trial_id_for(ast_sha, snap.hash)
    oos_path = registry.write_oos_returns(trial_id, base, path=v4_path)
    report = TrialReport(
        trial_id=trial_id, family=family, dsl_text=dsl_text, ast_sha256=ast_sha,
        snapshot_hash=snap.hash, cert_hash=cert_hash, created_at=registry.now_iso(),
        metrics=metrics, gates=gs,
        verdict="PROMOTED" if all(g.passed for g in gs) else "JAILED",
        autopsy=build_autopsy(gs), oos_returns_path=oos_path)
    saved = registry.save_trial(_row(report), path=v4_path)
    return _load_report(saved)


__all__ = [
    "Autopsy", "AutopsyFinding", "GateResult", "TrialReport", "autopsy",
    "benchmark_returns", "build_autopsy", "evaluate", "gate_g0", "gate_g1", "gate_g2",
    "gate_g3", "gate_g4", "gate_g5", "gate_g6", "gate_g7", "gates", "hansen_spa",
    "portfolio_returns", "position_changes", "reality_check", "registry",
    "variant_returns", "variant_strategies", "whites_reality_check",
]
