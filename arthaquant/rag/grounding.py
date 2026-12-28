from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

_SCALE: dict[str, Decimal] = {
    "thousand": Decimal(10) ** 3,
    "million": Decimal(10) ** 6,
    "mn": Decimal(10) ** 6,
    "billion": Decimal(10) ** 9,
    "bn": Decimal(10) ** 9,
    "trillion": Decimal(10) ** 12,
    "crore": Decimal(10) ** 7,
    "crores": Decimal(10) ** 7,
    "lakh": Decimal(10) ** 5,
    "lakhs": Decimal(10) ** 5,
}
_CURRENCY: dict[str, str] = {
    "₹": "INR",
    "rs": "INR",
    "rs.": "INR",
    "inr": "INR",
    "$": "USD",
    "usd": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
}
_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december"
)
_MASK_PATTERNS = (
    re.compile(rf"\b(?:{_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b", re.I),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTHS}),?\s+\d{{4}}\b", re.I),
    re.compile(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b"),
    re.compile(r"\bq[1-4]\s*fy\s*\d{2,4}\b", re.I),
    re.compile(r"\bfy\s*\d{2,4}\b", re.I),
    re.compile(r"\bq[1-4]\b", re.I),
    re.compile(r"\bpages?\s+\d+(?:\s*-\s*\d+)?\b", re.I),
)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<currency>₹|Rs\.?|INR|\$|USD|€|£|¥)?\s*"
    r"(?P<number>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s*(?P<unit>%|percent\b|per\s+cent\b|pct\b|bps\b|bp\b|crores?\b|lakhs?\b|"
    r"million\b|mn\b|billion\b|bn\b|trillion\b|thousand\b))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NumberClaim:
    raw: str
    value: Decimal
    kind: str
    scale: str | None
    normalized: Decimal
    currency: str | None


@dataclass(frozen=True)
class GroundingReport:
    claims: tuple[NumberClaim, ...]
    supported: tuple[NumberClaim, ...]
    unsupported: tuple[NumberClaim, ...]

    @property
    def grounded(self) -> bool:
        return not self.unsupported

    @property
    def accuracy(self) -> float:
        if not self.claims:
            return 1.0
        return len(self.supported) / len(self.claims)

    @property
    def hallucinated(self) -> list[str]:
        return [c.raw for c in self.unsupported]


def _mask(text: str) -> str:
    for pattern in _MASK_PATTERNS:
        text = pattern.sub(" ", text)
    return text


def _unit_kind(unit: str | None) -> tuple[str, str | None]:
    if unit is None:
        return "plain", None
    u = " ".join(unit.lower().split())
    if u in {"%", "percent", "per cent", "pct"}:
        return "percent", None
    if u in {"bp", "bps"}:
        return "bps", None
    if u in _SCALE:
        return "plain", u
    return "plain", None


def extract_claims(text: str) -> list[NumberClaim]:
    claims: list[NumberClaim] = []
    for match in _NUMBER_RE.finditer(_mask(text)):
        number = match.group("number").replace(",", "")
        value = Decimal(number)
        kind, scale = _unit_kind(match.group("unit"))
        currency_raw = match.group("currency")
        currency = _CURRENCY.get(currency_raw.lower()) if currency_raw else None
        if (
            kind == "plain"
            and scale is None
            and currency is None
            and Decimal(1900) <= value <= Decimal(2100)
            and value == value.to_integral_value()
        ):
            continue
        normalized = value * _SCALE[scale] if scale is not None else value
        claims.append(
            NumberClaim(
                raw=" ".join(match.group(0).split()),
                value=value,
                kind=kind,
                scale=scale,
                normalized=normalized,
                currency=currency,
            )
        )
    return claims


def _supports(claim: NumberClaim, source: NumberClaim) -> bool:
    if claim.kind != source.kind:
        return False
    if claim.currency and source.currency and claim.currency != source.currency:
        return False
    if claim.kind != "plain":
        return claim.value == source.value
    if claim.scale is not None:
        return claim.normalized == source.normalized
    return claim.value == source.value


def verify_claims(text: str, sources: str | Sequence[str]) -> GroundingReport:
    source_texts = [sources] if isinstance(sources, str) else list(sources)
    source_claims = [c for src in source_texts for c in extract_claims(src)]
    claims = extract_claims(text)
    supported: list[NumberClaim] = []
    unsupported: list[NumberClaim] = []
    for claim in claims:
        if any(_supports(claim, src) for src in source_claims):
            supported.append(claim)
        else:
            unsupported.append(claim)
    return GroundingReport(tuple(claims), tuple(supported), tuple(unsupported))
