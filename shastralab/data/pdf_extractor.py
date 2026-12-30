"""Structured filing/PDF metric extraction with calibrated confidence scores."""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel, Field
from pypdf import PdfReader

_NUM = r"\d[\d,]*(?:\.\d+)?"
_CUR = r"₹|rs\.?\s*|inr\s*|\$\s*|usd\s*"
_UNIT = r"crores?|cr\b|billions?|bn\b|millions?|mn\b"

_DECLARED = re.compile(
    rf"(?:(?P<cur1>{_CUR})\s+in\s+(?P<u1>crores?|billions?|millions?)"
    rf"|in\s+(?P<cur2>{_CUR})?\s*(?P<u2>crores?|billions?|millions?))",
    re.IGNORECASE,
)


class _Amount(NamedTuple):
    value: float
    unit: str | None
    currency: str | None
    confidence: float
    start: int


class StructuredFilingMetrics(BaseModel):
    ticker: str = ""
    period: str = ""
    revenue: float | None = None
    revenue_unit: str | None = None
    revenue_yoy_pct: float | None = None
    operating_margin_pct: float | None = None
    net_margin_pct: float | None = None
    guidance_text: str | None = None
    confidence_scores: dict[str, float] = Field(default_factory=dict)
    overall_confidence: float = 0.0


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _detect_currency(raw: str | None) -> str | None:
    if not raw:
        return None
    if "₹" in raw or re.search(r"\brs\.?\b|\binr\b", raw, re.IGNORECASE):
        return "INR"
    if "$" in raw or re.search(r"\busd\b", raw, re.IGNORECASE):
        return "USD"
    return None


def _normalize_unit(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip().lower()
    if s.startswith("crore") or s == "cr":
        return "crore"
    if s in {"billion", "billions", "bn"}:
        return "billion"
    if s in {"million", "millions", "mn"}:
        return "million"
    return s or None


def _declared_unit(text: str, pos: int) -> tuple[str | None, str | None]:
    matches = list(_DECLARED.finditer(text[:pos]))
    if not matches:
        return None, None
    m = matches[-1]
    unit = _normalize_unit(m.group("u1") or m.group("u2"))
    currency = _detect_currency(m.group("cur1") or m.group("cur2"))
    if currency is None:
        currency = _detect_currency(m.group(0))
    return unit, currency


def _find_amount(text: str, patterns: list[re.Pattern[str]]) -> _Amount | None:
    for pattern in patterns:
        m = pattern.search(text)
        if not m:
            continue
        groups = m.groupdict()
        raw_unit = _normalize_unit(groups.get("unit"))
        raw_cur = _detect_currency(groups.get("cur"))
        unit, currency = raw_unit, raw_cur
        if unit is None or currency is None:
            declared_unit, declared_cur = _declared_unit(text, m.start())
            unit = unit or declared_unit
            currency = currency or declared_cur
        if currency is None:
            window = text[max(0, m.start() - 60) : m.end() + 20]
            currency = _detect_currency(window)
        conf = 0.4
        conf += 0.25 if raw_unit else (0.1 if unit else 0.0)
        conf += 0.2 if raw_cur else (0.1 if currency else 0.0)
        value = float(groups["num"].replace(",", ""))
        return _Amount(value, unit, currency, min(0.95, conf), m.start())
    return None


_REVENUE_ADJ = re.compile(
    rf"(?:gross\s+|net\s+|quarterly\s+|reported\s+)?revenues?\s*"
    rf"(?:(?:was|were|is)\s+(?:at\s+)?|at\s+|of\s+|reaching\s+)?"
    rf"(?P<cur>{_CUR})?(?P<num>{_NUM})(?!\s*%)\s*(?P<unit>{_UNIT})?",
    re.IGNORECASE,
)
_REVENUE_GROWTH_TO = re.compile(
    rf"(?:gross\s+|net\s+|reported\s+)?revenues?\s+"
    rf"(?:grew|increased|rose|declined|decreased|fell)\s+(?:by\s+)?"
    rf"[+-]?\d+(?:\.\d+)?\s*(?:%|percent)\s+to\s+"
    rf"(?P<cur>{_CUR})?(?P<num>{_NUM})(?!\s*%)\s*(?P<unit>{_UNIT})?",
    re.IGNORECASE,
)
_REVENUE_VERB = re.compile(
    rf"(?:delivered|posted|reported|announced)\s+(?:quarterly\s+|consolidated\s+)?"
    rf"(?:revenues?\s+of\s+)?(?P<cur>{_CUR})?(?P<num>{_NUM})(?!\s*%)\s*"
    rf"(?P<unit>{_UNIT})",
    re.IGNORECASE,
)
_REVENUE_PATTERNS = [_REVENUE_ADJ, _REVENUE_GROWTH_TO, _REVENUE_VERB]

_NET_INCOME = re.compile(
    rf"net\s+income\b[^0-9%.]{{0,45}}?(?P<cur>{_CUR})?(?P<num>{_NUM})(?!\s*%)\s*"
    rf"(?P<unit>{_UNIT})?",
    re.IGNORECASE,
)
_PROFIT_AFTER_TAX = re.compile(
    rf"profit\s+after\s+tax\b(?:\s*\(pat\))?[^0-9%.]{{0,40}}?(?P<cur>{_CUR})?"
    rf"(?P<num>{_NUM})(?!\s*%)\s*(?P<unit>{_UNIT})?",
    re.IGNORECASE,
)
_NET_PROFIT = re.compile(
    rf"net\s+profit\b(?:\s*\([^)]*\))?[^0-9%.]{{0,35}}?(?P<cur>{_CUR})?"
    rf"(?P<num>{_NUM})(?!\s*%)\s*(?P<unit>{_UNIT})?",
    re.IGNORECASE,
)
_OPERATING_INCOME = re.compile(
    rf"operating\s+(?:income|profit)\b(?:\s*\([^)]*\))?[^0-9%.]{{0,35}}?"
    rf"(?P<cur>{_CUR})?(?P<num>{_NUM})(?!\s*%)\s*(?P<unit>{_UNIT})?",
    re.IGNORECASE,
)
_NET_INCOME_PATTERNS = [_NET_INCOME, _PROFIT_AFTER_TAX, _NET_PROFIT]
_OPERATING_PATTERNS = [_OPERATING_INCOME]

_CLAUSE = r"(?:(?!\.\s).){0,110}?"
_YOY_SIGNED = re.compile(
    rf"revenues?{_CLAUSE}([+-])\s*(\d+(?:\.\d+)?)\s*(?:%|percent)\s*"
    r"(?:YoY|year[- ]on[- ]year|year over year)",
    re.IGNORECASE,
)
_YOY_WORD = re.compile(
    rf"revenues?{_CLAUSE}(growth\s+of|grew(?:\s+by)?|increased(?:\s+by)?|up|"
    r"rose(?:\s+by)?|decline[sd]?(?:\s+of)?|decreased?(?:\s+by)?|down|fall\s+of)\s*"
    r"(\d+(?:\.\d+)?)\s*(?:%|percent)",
    re.IGNORECASE,
)
_YOY_DIRECT = re.compile(
    rf"revenues?{_CLAUSE}([+-])?\s*(\d+(?:\.\d+)?)\s*(?:%|percent)\s*"
    r"(?:YoY|year[- ]on[- ]year|year over year)",
    re.IGNORECASE,
)
_YOY_TABLE = re.compile(
    r"(?:gross\s+|net\s+)?revenues?\s+[\d,]+\s+[\d,]+\s+[\d,]+\s+(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

_OPERATING_MARGIN = re.compile(
    r"operating\s+margin\b[^0-9%]{0,25}?([+-]?\d+(?:\.\d+)?)\s*(?:%|percent)",
    re.IGNORECASE,
)
_NET_MARGIN = re.compile(
    r"net\s+margin\b[^0-9%]{0,25}?([+-]?\d+(?:\.\d+)?)\s*(?:%|percent)",
    re.IGNORECASE,
)

_GUIDANCE_STRONG = re.compile(
    r"\b(guidance|outlook|expects?|expected|forecast|anticipates?|projects?|target|"
    r"reaffirm\w*|visibility)\b",
    re.IGNORECASE,
)
_GUIDANCE_WEAK = re.compile(
    r"\b(confiden\w*|order\s+book|tcv|deal\s+wins?|pipeline|resilien\w*|milestone)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_SCALE = {"crore": 1e7, "million": 1e6, "billion": 1e9}


def _ratio_pct(numerator: _Amount | None, denominator: _Amount | None) -> float | None:
    if numerator is None or denominator is None:
        return None
    if numerator.unit not in _SCALE or denominator.unit not in _SCALE:
        return None
    if (
        numerator.currency
        and denominator.currency
        and numerator.currency != denominator.currency
    ):
        return None
    top = numerator.value * _SCALE[numerator.unit]
    bottom = denominator.value * _SCALE[denominator.unit]
    if bottom <= 0:
        return None
    pct = top / bottom * 100.0
    return pct if -100.0 <= pct <= 150.0 else None


def _extract_yoy(text: str) -> tuple[float | None, float]:
    for pattern in (_YOY_SIGNED, _YOY_WORD, _YOY_DIRECT):
        m = pattern.search(text)
        if not m:
            continue
        if pattern is _YOY_SIGNED:
            value = float(m.group(2))
            if m.group(1) == "-":
                value = -value
            return value, 0.9
        if pattern is _YOY_WORD:
            word = m.group(1).lower()
            value = float(m.group(2))
            if any(tok in word for tok in ("decline", "decreas", "down", "fall")):
                value = -value
            has_yoy = bool(
                re.search(
                    r"YoY|year[- ]on[- ]year|year over year",
                    text[max(0, m.start() - 5) : m.end() + 20],
                    re.IGNORECASE,
                )
            )
            return value, 0.9 if has_yoy else 0.75
        value = float(m.group(2))
        if m.group(1) == "-":
            value = -value
        return value, 0.8
    m = _YOY_TABLE.search(text)
    if m:
        return float(m.group(1)), 0.55
    return None, 0.0


def _extract_guidance(text: str) -> tuple[str | None, float]:
    matches: list[tuple[str, bool, bool]] = []
    for sentence in _SENTENCE_SPLIT.split(text):
        s = sentence.strip(" •-\t")
        if len(s) < 15:
            continue
        strong = bool(_GUIDANCE_STRONG.search(s))
        weak = bool(_GUIDANCE_WEAK.search(s))
        if strong or weak:
            matches.append((s, strong, weak))
    if not matches:
        return None, 0.0
    chosen = " ".join(m[0] for m in matches[:2])
    if len(chosen) > 300:
        chosen = chosen[:300].rstrip()
    conf = 0.8 if any(m[1] for m in matches[:2]) else 0.5
    if any(m[1] and m[2] for m in matches[:2]):
        conf = 0.85
    return chosen, conf


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    reader = PdfReader(str(pdf_path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def extract_filing_metrics(
    text: str, ticker: str = "", period: str = ""
) -> StructuredFilingMetrics:
    cleaned = _clean(text)
    revenue = _find_amount(cleaned, _REVENUE_PATTERNS)
    yoy, yoy_conf = _extract_yoy(cleaned) if revenue is not None or cleaned else (None, 0.0)
    if revenue is None:
        yoy, yoy_conf = None, 0.0
    net_income = _find_amount(cleaned, _NET_INCOME_PATTERNS)
    operating_income = _find_amount(cleaned, _OPERATING_PATTERNS)

    op_match = _OPERATING_MARGIN.search(cleaned)
    op_margin = float(op_match.group(1)) if op_match else None
    op_conf = 0.9 if op_margin is not None else 0.0
    if op_margin is None:
        derived = _ratio_pct(operating_income, revenue)
        if derived is not None:
            op_margin = derived
            op_conf = 0.6

    net_match = _NET_MARGIN.search(cleaned)
    net_margin = float(net_match.group(1)) if net_match else None
    net_conf = 0.9 if net_margin is not None else 0.0
    if net_margin is None:
        derived = _ratio_pct(net_income, revenue)
        if derived is not None:
            net_margin = derived
            net_conf = 0.6

    guidance, guidance_conf = _extract_guidance(cleaned)
    revenue_unit = (
        f"{revenue.currency} {revenue.unit}"
        if revenue is not None and revenue.currency and revenue.unit
        else (revenue.unit if revenue is not None else None)
    )
    confidence_scores = {
        "revenue": revenue.confidence if revenue is not None else 0.0,
        "revenue_yoy_pct": yoy_conf if yoy is not None else 0.0,
        "operating_margin_pct": op_conf if op_margin is not None else 0.0,
        "net_margin_pct": net_conf if net_margin is not None else 0.0,
        "guidance_text": guidance_conf if guidance is not None else 0.0,
    }
    weights = {
        "revenue": 0.30,
        "revenue_yoy_pct": 0.20,
        "operating_margin_pct": 0.20,
        "net_margin_pct": 0.15,
        "guidance_text": 0.15,
    }
    overall = float(
        sum(confidence_scores[k] * weights[k] for k in weights) / sum(weights.values())
    )
    return StructuredFilingMetrics(
        ticker=ticker,
        period=period,
        revenue=revenue.value if revenue is not None else None,
        revenue_unit=revenue_unit,
        revenue_yoy_pct=yoy,
        operating_margin_pct=op_margin,
        net_margin_pct=net_margin,
        guidance_text=guidance,
        confidence_scores=confidence_scores,
        overall_confidence=min(1.0, max(0.0, overall)),
    )


def extract_from_pdf(
    pdf_path: str | Path, ticker: str = "", period: str = ""
) -> StructuredFilingMetrics:
    return extract_filing_metrics(extract_text_from_pdf(pdf_path), ticker=ticker, period=period)
