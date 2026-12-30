"""Schemas for the calibrated adversarial investment committee."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from arthaquant.hashing import sha256_json
from arthaquant.pit import calendar as cal


class Evidence(BaseModel):
    kind: Literal["sql", "doc"]
    sql: str | None = None
    sql_sha256: str | None = None
    result_sha256: str | None = None
    result: list[dict[str, Any]] | None = None
    chunk_id: str | None = None
    start: int | None = None
    end: int | None = None
    span_sha256: str | None = None
    text: str | None = None


class Claim(BaseModel):
    claim_id: str = ""
    agent: str
    round: int = 1
    stance: Literal["support", "oppose", "neutral", "attack"] = "neutral"
    text: str
    target_claim_id: str | None = None
    feature: str | None = None
    evidence: Evidence | None = None
    verified: bool | None = None
    reject_reason: str | None = None

    @model_validator(mode="after")
    def _deterministic_id(self) -> Claim:
        if self.claim_id:
            return self
        payload = {
            "agent": self.agent,
            "round": self.round,
            "stance": self.stance,
            "text": self.text,
            "target": self.target_claim_id,
            "evidence": self.evidence.model_dump(mode="json") if self.evidence else None,
        }
        self.claim_id = sha256_json(payload)[:32]
        return self


class AgentView(BaseModel):
    agent: str
    prob_up: float
    claims: list[Claim] = Field(default_factory=list)


class Verdict(BaseModel):
    claim_id: str
    verified: bool
    reason: str | None = None
    sql: str | None = None
    result: list[dict[str, Any]] | None = None
    span: str | None = None

    @property
    def ok(self) -> bool:
        return self.verified

    @property
    def reject_reason(self) -> str | None:
        return self.reason


class DebateResult(BaseModel):
    debate_id: str
    ticker: str
    horizon_days: int
    snapshot_hash: str
    as_of: datetime
    code_version: str
    views: list[AgentView]
    claims: list[Claim]
    verdicts: list[Verdict]
    weights: dict[str, float]
    probs: dict[str, float] = Field(default_factory=dict)
    delta: dict[str, float] = Field(default_factory=dict)
    pooled_prob: float
    kelly_fraction: float
    kelly_capped: float
    dissent: list[str] = Field(default_factory=list)
    graph: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _utc(self) -> DebateResult:
        self.as_of = cal.require_utc(self.as_of)
        return self

    @property
    def pooled_p(self) -> float:
        return self.pooled_prob

    @property
    def agent_probs(self) -> dict[str, float]:
        return {view.agent: view.prob_up for view in self.views}
