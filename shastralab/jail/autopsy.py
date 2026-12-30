"""Structured Overfit Jail autopsy: cause priority, findings and markdown."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from shastralab.jail.gates import GateResult

CAUSE_BY_GATE = {
    "G0": ("LOOKAHEAD", 0),
    "G1": ("INSUFFICIENT_DATA", 1),
    "G2": ("OVERFIT", 2),
    "G3": ("OVERFIT", 2),
    "G4": ("OVERFIT", 2),
    "G5": ("DATA_SNOOPING", 3),
    "G6": ("COST_FRAGILE", 4),
    "G7": ("PARAM_FRAGILE", 5),
}


class AutopsyFinding(BaseModel):
    gate: str
    cause: str
    passed: bool
    value: float
    threshold: float
    detail: str


class Autopsy(BaseModel):
    primary_cause: str
    findings: list[AutopsyFinding]
    markdown: str


def _finding(gate: GateResult) -> AutopsyFinding:
    cause, _rank = CAUSE_BY_GATE.get(gate.gate, ("UNKNOWN", 99))
    return AutopsyFinding(
        gate=gate.gate, cause=cause, passed=gate.passed,
        value=gate.value, threshold=gate.threshold, detail=gate.detail,
    )


def _markdown(findings: list[AutopsyFinding], primary: str) -> str:
    lines = [f"**Primary cause:** {primary}", "", "| gate | passed | value | threshold | detail |",
             "|---|---|---|---|---|"]
    for f in findings:
        lines.append(
            f"| {f.gate} | {f.passed} | {f.value:.6g} | {f.threshold:.6g} | {f.detail} |"
        )
    return "\n".join(lines)


def build_autopsy(gates: list[GateResult]) -> Autopsy:
    findings = [_finding(g) for g in gates]
    failed = [g for g in gates if not g.passed]
    if not failed:
        primary = "NONE"
    else:
        ranked = sorted(
            failed, key=lambda g: CAUSE_BY_GATE.get(g.gate, ("UNKNOWN", 99))[1]
        )
        primary = CAUSE_BY_GATE.get(ranked[0].gate, ("UNKNOWN", 99))[0]
    return Autopsy(primary_cause=primary, findings=findings, markdown=_markdown(findings, primary))
