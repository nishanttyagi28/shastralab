"""Deterministic three-round IC debate, adversarial rebuttals and log pooling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from arthaquant.hashing import sha256_json
from arthaquant.pit.snapshot import Snapshot, bars_tr
from arthaquant.quant.stats import newey_west_tstat

from .agents import (
    AGENT_BULL,
    AGENT_FUNCS,
    AGENT_NAMES,
    AGENT_REGIME,
    AGENT_SHORT,
    AGENT_SKEPTIC,
    AgentView,
    build_context,
)
from .backfill import save_debate
from .calibration import fractional_kelly, hedge_weights, log_pool
from .claims import Claim, DebateResult, Verdict
from .verifier import verify_many

CODE_VERSION = "4a.0"


def debate_id_for(
    snapshot_hash: str, ticker: str, horizon_days: int, code_version: str = CODE_VERSION
) -> str:
    return sha256_json({"snapshot_hash": snapshot_hash, "ticker": ticker,
                        "horizon_days": int(horizon_days), "code_version": code_version})


def _feature_tstat(
    snap: Snapshot, ticker: str, feature: str, cache: dict[str, float] | None = None
) -> float:
    kind = feature if feature in ("momentum", "trend") else "daily"
    if cache is not None and kind in cache:
        return cache[kind]
    frame = bars_tr(snap, [ticker]).sort_values("session_date")
    if len(frame) < 6:
        return 0.0
    close = frame["close_tr"].to_numpy(dtype=float)
    win = min(20, len(close) - 2) if kind == "momentum" else min(63, max(2, len(close) - 2))
    series = (close[1:] / close[:-1] - 1.0 if kind == "daily"
              else close[win:] / close[:-win] - 1.0)
    value = float(newey_west_tstat(series)) if len(series) >= 4 else 0.0
    if cache is not None:
        cache[kind] = value
    return value


def _verified(claims: list[Claim], verdicts: list[Verdict]) -> set[str]:
    return {v.claim_id for v in verdicts if v.verified}


def _skeptic_rebuttals(
    snap: Snapshot, ticker: str, views: list[AgentView], ok: set[str],
    cache: dict[str, float],
) -> list[Claim]:
    out: list[Claim] = []
    for view in views:
        if view.agent == AGENT_SKEPTIC:
            continue
        for claim in view.claims:
            if claim.claim_id not in ok or not claim.feature or claim.feature == "fundamentals":
                continue
            if abs(_feature_tstat(snap, ticker, claim.feature, cache)) >= 2.0:
                continue
            out.append(Claim(
                agent=AGENT_SKEPTIC, round=2, stance="attack",
                target_claim_id=claim.claim_id, feature=claim.feature,
                evidence=claim.evidence,
                text=f"Skeptic: Newey-West evidence is weak for {claim.feature}; {claim.text}",
            ))
    return out


def _short_rebuttals(views: list[AgentView], ok: set[str], ctx: dict[str, Any]) -> list[Claim]:
    hits = int(ctx["red_flag_hits"])
    if hits <= 0:
        return []
    out: list[Claim] = []
    for view in views:
        if view.agent != AGENT_BULL:
            continue
        for claim in view.claims:
            if claim.claim_id in ok and claim.feature == "revenue_growth":
                out.append(Claim(
                    agent=AGENT_SHORT, round=2, stance="attack",
                    target_claim_id=claim.claim_id, feature="red_flag",
                    evidence=ctx["red_flag_evidence"],
                    text=f"Forensic: red-flag filing hits are {hits}; growth claim is contested.",
                ))
    return out


def _regime_rebuttals(views: list[AgentView], ok: set[str], ctx: dict[str, Any]) -> list[Claim]:
    if float(ctx["crisis_prob"]) <= 0.6:
        return []
    hit, n = float(ctx["regime_hit"]), int(ctx["regime_n"])
    out: list[Claim] = []
    for view in views:
        if view.agent not in (AGENT_BULL, AGENT_SHORT):
            continue
        for claim in view.claims:
            if claim.claim_id not in ok or claim.stance not in ("support", "oppose"):
                continue
            out.append(Claim(
                agent=AGENT_REGIME, round=2, stance="attack",
                target_claim_id=claim.claim_id, feature="vol_conditional",
                evidence=ctx["regime_evidence"],
                text="Regime officer: crisis probability is elevated; volatility-tercile "
                     f"hit rate is {hit:.4f} over {n} windows.",
            ))
    return out


def build_rebuttals(
    snap: Snapshot, ticker: str, views: list[AgentView], verdicts: list[Verdict],
    ctx: dict[str, Any],
) -> list[Claim]:
    ok = _verified([c for v in views for c in v.claims], verdicts)
    return (_skeptic_rebuttals(snap, ticker, views, ok, {})
            + _short_rebuttals(views, ok, ctx) + _regime_rebuttals(views, ok, ctx))


def mark_claims(claims: list[Claim], verdicts: list[Verdict]) -> list[Claim]:
    by_id = {verdict.claim_id: verdict for verdict in verdicts}
    marked: list[Claim] = []
    for claim in claims:
        verdict = by_id.get(claim.claim_id)
        marked.append(claim.model_copy(update={
            "verified": bool(verdict and verdict.verified),
            "reject_reason": verdict.reason if verdict is not None else "unverified",
        }))
    return marked


def _delta_values(views: list[AgentView], marked: list[Claim]) -> dict[str, float]:
    attacked = {
        c.target_claim_id for c in marked
        if c.round >= 2 and c.verified and c.target_claim_id
    }
    deltas: dict[str, float] = {}
    for view in views:
        openings = [
            c for c in marked if c.agent == view.agent and c.round == 1 and c.verified
        ]
        if not openings:
            deltas[view.agent] = 0.0
            continue
        hit = sum(1 for c in openings if c.claim_id in attacked)
        deltas[view.agent] = min(0.9, hit / len(openings))
    return deltas


def _shrink(prob: float, delta: float) -> float:
    return min(0.98, max(0.02, 0.5 + (float(prob) - 0.5) * (1.0 - delta)))


def _dissent(probs: dict[str, float], pooled: float) -> list[str]:
    return sorted(
        name for name, prob in probs.items()
        if abs(prob - pooled) >= 0.15 or (prob - 0.5) * (pooled - 0.5) < 0.0
    )


def build_graph(
    ticker: str, views: list[AgentView], claims: list[Claim],
    probs: dict[str, float], weights: dict[str, float],
) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = [
        {"id": view.agent, "name": view.agent, "category": "agent",
         "prob_up": float(view.prob_up), "value": float(probs.get(view.agent, view.prob_up)),
         "weight": float(weights.get(view.agent, 0.0)), "symbolSize": 44}
        for view in views
    ]
    edges: list[dict[str, Any]] = []
    for claim in claims:
        nodes.append({
            "id": claim.claim_id, "name": claim.claim_id[:8], "category": "claim",
            "text": claim.text, "agent": claim.agent, "round": claim.round,
            "verified": bool(claim.verified), "symbolSize": 16,
            "target_claim_id": claim.target_claim_id,
        })
        edges.append({"source": claim.agent, "target": claim.claim_id,
                      "relation": "attack" if claim.target_claim_id else "claim"})
        if claim.target_claim_id:
            edges.append({"source": claim.claim_id, "target": claim.target_claim_id,
                          "relation": "attacks"})
    return {"ticker": ticker, "nodes": nodes, "edges": edges}


def _prepare(
    snap: Snapshot, ticker: str, horizon_days: int
) -> tuple[dict[str, Any], list[AgentView], list[Claim], list[Verdict]]:
    ctx = build_context(snap, ticker, horizon_days)
    views = [fn(snap, ticker, ctx) for fn in AGENT_FUNCS]
    openings = [claim for view in views for claim in view.claims]
    verdicts = verify_many(openings, snap)
    rebuttals = build_rebuttals(snap, ticker, views, verdicts, ctx)
    all_verdicts = verdicts + verify_many(rebuttals, snap)
    marked = mark_claims(openings + rebuttals, all_verdicts)
    return ctx, views, marked, all_verdicts


def run_debate(
    snap: Snapshot, ticker: str, horizon_days: int = 20, *,
    persist: bool = True, v4_path: Path | None = None,
) -> DebateResult:
    _ctx, views, marked, verdicts = _prepare(snap, ticker, int(horizon_days))
    deltas = _delta_values(views, marked)
    raw_probs = {view.agent: float(view.prob_up) for view in views}
    adjusted = {
        agent: _shrink(prob, deltas.get(agent, 0.0)) for agent, prob in raw_probs.items()
    }
    weights = hedge_weights(snap.as_of, list(AGENT_NAMES), v4_path=v4_path)
    weights = {agent: float(weights.get(agent, 1.0 / len(AGENT_NAMES)))
               for agent in AGENT_NAMES}
    total_w = sum(weights.values()) or 1.0
    weights = {agent: weight / total_w for agent, weight in weights.items()}
    pooled = log_pool(adjusted, weights)
    full_views = [
        AgentView(agent=view.agent, prob_up=float(view.prob_up),
                  claims=[c for c in marked if c.agent == view.agent])
        for view in views
    ]
    result = DebateResult(
        debate_id=debate_id_for(snap.hash, ticker, int(horizon_days)),
        ticker=ticker, horizon_days=int(horizon_days), snapshot_hash=snap.hash,
        as_of=snap.as_of, code_version=CODE_VERSION, views=full_views,
        claims=marked, verdicts=verdicts, weights=weights, probs=adjusted,
        delta=deltas, pooled_prob=float(pooled),
        kelly_fraction=0.5 * (2.0 * pooled - 1.0),
        kelly_capped=fractional_kelly(pooled),
        dissent=_dissent(adjusted, pooled),
        graph=build_graph(ticker, views, marked, adjusted, weights),
    )
    if persist:
        save_debate(result, v4_path=v4_path)
    return result


__all__ = ["CODE_VERSION", "build_graph", "build_rebuttals", "debate_id_for",
           "mark_claims", "run_debate"]
