"""Optional LLM narrator sandboxed by v3 verify_claims."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any

from arthaquant.ic.claims import DebateResult
from arthaquant.ic.evidence import evidence_text
from arthaquant.rag.grounding import verify_claims

_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def sources_for(result: DebateResult) -> list[str]:
    sources: list[str] = []
    for claim in result.claims:
        if not claim.verified or claim.evidence is None:
            continue
        text = evidence_text(claim.evidence)
        if text:
            sources.append(text)
        sources.append(claim.text)
    return sources


def _prompt(result: DebateResult) -> str:
    lines = [
        f"Narrate the investment committee view for {result.ticker}.",
        "Use only numbers present in the verified evidence below.",
        f"Pooled probability: {result.pooled_prob:.4f}",
    ]
    for claim in result.claims:
        if claim.verified:
            lines.append(f"[{claim.agent}] {claim.text}")
    return "\n".join(lines)


def sandbox_text(
    text: str, sources: Sequence[str]
) -> tuple[list[str], list[str]]:
    kept: list[str] = []
    dropped: list[str] = []
    for raw in _SENTENCE.split(text or ""):
        sentence = raw.strip()
        if not sentence:
            continue
        report = verify_claims(sentence, list(sources))
        if report.grounded:
            kept.append(sentence)
        else:
            dropped.append(sentence)
    return kept, dropped


def narrate_report(
    result: DebateResult, llm: Callable[[str], str] | None = None
) -> dict[str, Any]:
    sources = sources_for(result)
    if llm is None:
        default = " ".join(c.text for c in result.claims if c.verified)
        raw = default
    else:
        raw = llm(_prompt(result))
    kept, dropped = sandbox_text(raw, sources)
    return {"text": " ".join(kept), "kept": kept, "dropped": dropped}


def narrate(result: DebateResult, llm: Callable[[str], str] | None = None) -> str:
    return str(narrate_report(result, llm)["text"])


__all__ = ["narrate", "narrate_report", "sandbox_text", "sources_for"]
