"""Model artifacts with `trained_through` PIT enforcement, plus certificate schemas."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, field_validator

from arthaquant.pit import calendar as cal
from arthaquant.pit.snapshot import Snapshot


@dataclass(frozen=True)
class ModelArtifact:
    artifact_id: str
    kind: str
    trained_through: datetime
    params_sha256: str
    path: str
    known_at: datetime


def assert_usable(artifact: ModelArtifact, snap: Snapshot) -> None:
    trained = cal.require_utc(artifact.trained_through)
    known = cal.require_utc(artifact.known_at)
    as_of = cal.require_utc(snap.as_of)
    if trained > as_of:
        raise ValueError(
            f"artifact {artifact.artifact_id} trained_through {trained.isoformat()} "
            f"is after snapshot as_of {as_of.isoformat()}"
        )
    if known > as_of:
        raise ValueError(
            f"artifact {artifact.artifact_id} known_at {known.isoformat()} "
            f"is after snapshot as_of {as_of.isoformat()}"
        )


class ProbeResult(BaseModel):
    family: str
    t: datetime
    max_abs_diff: float
    passed: bool
    first_bad_key: str | None

    @field_validator("t")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return cal.require_utc(value)


class Certificate(BaseModel):
    subject_sha256: str
    snapshot_hash: str
    as_of_end: datetime
    n_probes: int
    seed: int
    families: dict[str, bool]
    canary_detected: bool
    quality_mix: dict[str, float]
    revision_flips: int
    verdict: Literal["ZERO_LEAKAGE_DETECTED", "LEAKAGE_DETECTED", "INVALID_AUDITOR"]
    first_violation: ProbeResult | None

    @field_validator("as_of_end")
    @classmethod
    def _aware_end(cls, value: datetime) -> datetime:
        return cal.require_utc(value)
