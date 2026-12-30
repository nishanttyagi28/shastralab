"""Probability calibration metrics, Hedge weights and log-pool opinions."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from arthaquant.ic.backfill import load_resolved_predictions
from arthaquant.pit import calendar as cal

_TOL = 1e-15


def hedge_weights(
    snap_as_of: datetime, agents: Sequence[str], eta: float | None = None,
    *, v4_path: Path | None = None,
) -> dict[str, float]:
    names = list(dict.fromkeys(str(a) for a in agents))
    k = len(names)
    if k == 0:
        return {}
    cutoff = cal.require_utc(snap_as_of)
    rows = [r for r in load_resolved_predictions(as_of=cutoff, v4_path=v4_path)
            if str(r["agent"]) in names]
    if not rows:
        return {name: 1.0 / k for name in names}
    eta_val = (math.sqrt(8.0 * math.log(k) / len(rows)) if k > 1 else 0.0) \
        if eta is None else float(eta)
    losses = {name: 0.0 for name in names}
    for row in rows:
        value = row.get("log_loss")
        if value is None:
            value = row.get("brier") or 0.0
        losses[str(row["agent"])] += float(value)
    log_w = {name: -eta_val * losses[name] for name in names}
    peak = max(log_w.values())
    raw = {name: math.exp(log_w[name] - peak) for name in names}
    total = sum(raw.values()) or 1.0
    return {name: raw[name] / total for name in names}


def _clip_prob(value: float) -> float:
    return min(0.98, max(0.02, float(value)))


def logit(prob: float) -> float:
    p = _clip_prob(prob)
    return math.log(p / (1.0 - p))


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def log_pool(probs: Mapping[str, float], weights: Mapping[str, float]) -> float:
    keys = list(probs)
    total = sum(float(weights.get(k, 1.0)) for k in keys)
    if not keys or total <= 0.0:
        return 0.5
    z = sum(float(weights.get(k, 1.0)) * logit(float(probs[k])) for k in keys) / total
    return float(sigmoid(z))


def fractional_kelly(prob: float, fraction: float = 0.5, cap: float = 0.25) -> float:
    raw = fraction * (2.0 * float(prob) - 1.0)
    return float(min(cap, max(0.0, raw)))


def _arrays(probs: Sequence[float], outcomes: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probs, dtype=float)
    o = np.asarray(outcomes, dtype=float)
    if p.shape != o.shape:
        raise ValueError("probs and outcomes must have the same length")
    return p, o


def brier_score(probs: Sequence[float], outcomes: Sequence[int]) -> float:
    p, o = _arrays(probs, outcomes)
    return float(np.mean((p - o) ** 2)) if p.size else 0.0


def _log_loss_one(prob: float, outcome: int) -> float:
    p = min(1.0 - _TOL, max(_TOL, float(prob)))
    return float(-(outcome * math.log(p) + (1 - outcome) * math.log(1.0 - p)))


def log_loss_score(probs: Sequence[float], outcomes: Sequence[int]) -> float:
    p, o = _arrays(probs, outcomes)
    if not p.size:
        return 0.0
    return float(np.mean([_log_loss_one(float(a), int(b)) for a, b in zip(p, o, strict=True)]))


@dataclass(frozen=True)
class MurphyDecomposition:
    reliability: float
    resolution: float
    uncertainty: float
    brier: float

    @property
    def rel(self) -> float:
        return self.reliability

    @property
    def res(self) -> float:
        return self.resolution

    @property
    def unc(self) -> float:
        return self.uncertainty


def _bin_index(probs: np.ndarray, n_bins: int) -> np.ndarray:
    return np.clip((probs * n_bins).astype(int), 0, n_bins - 1)


def murphy_decomposition(
    probs: Sequence[float], outcomes: Sequence[int], n_bins: int = 10
) -> MurphyDecomposition:
    p, o = _arrays(probs, outcomes)
    n = len(p)
    if n == 0 or n_bins < 1:
        return MurphyDecomposition(0.0, 0.0, 0.0, 0.0)
    idx = _bin_index(p, n_bins)
    base, rel, res = float(o.mean()), 0.0, 0.0
    for k in range(n_bins):
        mask = idx == k
        nk = int(mask.sum())
        if nk == 0:
            continue
        pbar, obar = float(p[mask].mean()), float(o[mask].mean())
        rel += (nk / n) * (pbar - obar) ** 2
        res += (nk / n) * (obar - base) ** 2
    return MurphyDecomposition(rel, res, base * (1.0 - base),
                               float(np.mean((p - o) ** 2)))


def expected_calibration_error(
    probs: Sequence[float], outcomes: Sequence[int], n_bins: int = 10
) -> float:
    p, o = _arrays(probs, outcomes)
    n = len(p)
    if n == 0 or n_bins < 1:
        return 0.0
    idx = _bin_index(p, n_bins)
    total = 0.0
    for k in range(n_bins):
        mask = idx == k
        nk = int(mask.sum())
        if nk:
            total += (nk / n) * abs(float(o[mask].mean()) - float(p[mask].mean()))
    return float(total)


ece = expected_calibration_error


def brier_skill_score(
    probs: Sequence[float], outcomes: Sequence[int], reference_probs: Sequence[float] | float
) -> float:
    p, o = _arrays(probs, outcomes)
    ref = (np.full_like(p, float(reference_probs)) if np.isscalar(reference_probs)
           else np.asarray(reference_probs, dtype=float))
    if not p.size:
        return 0.0
    bs_ref = float(np.mean((ref - o) ** 2))
    if bs_ref <= 0.0:
        return 0.0
    return float(1.0 - float(np.mean((p - o) ** 2)) / bs_ref)


def reliability_bins(
    probs: Sequence[float], outcomes: Sequence[int], n_bins: int = 10
) -> list[dict[str, float | int]]:
    p, o = _arrays(probs, outcomes)
    if not p.size or n_bins < 1:
        return []
    idx = _bin_index(p, n_bins)
    bins: list[dict[str, float | int]] = []
    for k in range(n_bins):
        mask = idx == k
        nk = int(mask.sum())
        if nk:
            bins.append({
                "bin": k, "low": k / n_bins, "high": (k + 1) / n_bins, "n": nk,
                "mean_pred": float(p[mask].mean()), "mean_outcome": float(o[mask].mean()),
            })
    return bins


def _metrics_for(
    probs: list[float], outcomes: list[int], references: list[float]
) -> dict[str, Any]:
    murphy = murphy_decomposition(probs, outcomes)
    return {
        "n": len(probs), "brier": brier_score(probs, outcomes),
        "log_loss": log_loss_score(probs, outcomes), "reliability": murphy.reliability,
        "resolution": murphy.resolution, "uncertainty": murphy.uncertainty,
        "rel": murphy.reliability, "res": murphy.resolution, "unc": murphy.uncertainty,
        "ece": expected_calibration_error(probs, outcomes),
        "bss_vs_skeptic": brier_skill_score(probs, outcomes, references),
        "reliability_bins": reliability_bins(probs, outcomes),
    }


def calibration_report(
    predictions: Sequence[Mapping[str, Any]] | None = None, *,
    as_of: datetime | None = None, v4_path: Path | None = None,
) -> dict[str, Any]:
    rows = (list(predictions) if predictions is not None else
            load_resolved_predictions(as_of=as_of, v4_path=v4_path))
    rows = [dict(r) for r in rows if r.get("outcome") is not None]
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["agent"]), []).append(row)
    ref_map = {
        (str(r.get("as_of")), str(r.get("ticker")), int(r.get("horizon_days", 0))):
            float(r["prob_up"]) for r in groups.get("Skeptic", [])
    }
    agents: dict[str, dict[str, Any]] = {}
    for agent in sorted(groups):
        items = groups[agent]
        probs = [float(r["prob_up"]) for r in items]
        outcomes = [int(r["outcome"]) for r in items]
        fallback = float(np.mean(outcomes)) if outcomes else 0.5
        refs = [ref_map.get((str(r.get("as_of")), str(r.get("ticker")),
                             int(r.get("horizon_days", 0))), fallback) for r in items]
        agents[agent] = _metrics_for(probs, outcomes, refs)
    leaderboard = [
        {"agent": name, **{k: v for k, v in metrics.items() if k != "reliability_bins"}}
        for name, metrics in agents.items()
    ]
    return {"n": len(rows), "agents": agents, "leaderboard": leaderboard}


__all__ = [
    "MurphyDecomposition", "brier_score", "brier_skill_score", "calibration_report",
    "ece", "expected_calibration_error", "fractional_kelly", "hedge_weights", "log_pool",
    "log_loss_score", "logit", "murphy_decomposition", "reliability_bins", "sigmoid",
]
