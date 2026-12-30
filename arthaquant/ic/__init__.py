"""Calibrated Adversarial Investment Committee (Wave 4a)."""

from __future__ import annotations

from arthaquant.ic.agents import (
    AGENT_BULL,
    AGENT_FUNCS,
    AGENT_NAMES,
    AGENT_REGIME,
    AGENT_SHORT,
    AGENT_SKEPTIC,
    agent_bull,
    agent_regime_tail,
    agent_short_seller,
    agent_skeptic,
    build_context,
    forensic_short_seller,
    quant_skeptic,
    regime_tail_officer,
)
from arthaquant.ic.backfill import (
    DEFAULT_TICKERS,
    backfill_weekly,
    init_v4_ic,
    load_resolved_predictions,
    resolve_predictions,
    save_debate,
)
from arthaquant.ic.calibration import (
    MurphyDecomposition,
    brier_score,
    brier_skill_score,
    calibration_report,
    ece,
    expected_calibration_error,
    fractional_kelly,
    hedge_weights,
    log_loss_score,
    log_pool,
    logit,
    murphy_decomposition,
    reliability_bins,
    sigmoid,
)
from arthaquant.ic.claims import AgentView, Claim, DebateResult, Evidence, Verdict
from arthaquant.ic.debate import (
    CODE_VERSION,
    build_graph,
    build_rebuttals,
    debate_id_for,
    run_debate,
)
from arthaquant.ic.evidence import evidence_text, rows_to_text, span_evidence, sql_evidence
from arthaquant.ic.narrator import narrate, narrate_report, sandbox_text
from arthaquant.ic.verifier import verify, verify_many

__all__ = [
    "AGENT_BULL", "AGENT_FUNCS", "AGENT_NAMES", "AGENT_REGIME", "AGENT_SHORT",
    "AGENT_SKEPTIC", "CODE_VERSION", "DEFAULT_TICKERS", "AgentView", "Claim",
    "DebateResult", "Evidence", "MurphyDecomposition", "Verdict", "agent_bull",
    "agent_regime_tail", "agent_short_seller", "agent_skeptic", "backfill_weekly",
    "brier_score", "brier_skill_score", "build_context", "build_graph",
    "build_rebuttals", "calibration_report", "debate_id_for", "ece",
    "evidence_text", "expected_calibration_error", "forensic_short_seller",
    "fractional_kelly", "hedge_weights", "init_v4_ic", "load_resolved_predictions",
    "log_loss_score", "log_pool", "logit", "murphy_decomposition", "narrate",
    "narrate_report", "quant_skeptic", "regime_tail_officer", "reliability_bins",
    "resolve_predictions", "rows_to_text", "run_debate", "sandbox_text", "save_debate",
    "sigmoid", "span_evidence", "sql_evidence", "verify", "verify_many",
]
