"""Reproducible SQL and filing-span evidence builders for IC claims."""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from shastralab.hashing import canonical_json, round_sig, sha256_json, sha256_text
from shastralab.pit.snapshot import Snapshot
from shastralab.rag.agent import _validate_readonly_sql

from .claims import Evidence

_ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)


def _clean_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool) or isinstance(value, (int, str)):
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float):
        return round_sig(value) if math.isfinite(value) else None
    return str(value)


def normalize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round floats to ten significant digits and stringify temporal scalars."""
    out: list[dict[str, Any]] = []
    for row in rows:
        out.append({str(key): _clean_value(val) for key, val in sorted(row.items())})
    return out


def _numeric_text(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return format(Decimal(str(value)), "f") if math.isfinite(value) else ""
    return str(value)


def rows_to_text(rows: list[dict[str, Any]] | None) -> str:
    """Numbers-only source text for v3 verify_claims grounding."""
    if not rows:
        return ""
    parts = [
        _numeric_text(value)
        for row in rows
        for value in row.values()
        if value is not None
    ]
    return " ".join(part for part in parts if part)


def evidence_text(evidence: Evidence) -> str:
    if evidence.kind == "sql":
        return rows_to_text(evidence.result)
    return evidence.text or ""


def run_sql(snap: Snapshot, sql: str) -> list[dict[str, Any]]:
    query = _validate_readonly_sql(sql)
    if not _ORDER_BY.search(query):
        raise ValueError("SQL evidence must contain ORDER BY")
    frame = snap.con.execute(query).fetchdf()
    rows = [
        {str(key): value for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]
    return normalize_rows(rows)


def sql_evidence(snap: Snapshot, sql: str) -> Evidence:
    query = _validate_readonly_sql(sql)
    rows = run_sql(snap, query)
    return Evidence(
        kind="sql",
        sql=query,
        sql_sha256=sha256_text(query),
        result_sha256=sha256_json(rows),
        result=rows,
    )


def span_evidence(snap: Snapshot, chunk_id: str, start: int, end: int) -> Evidence:
    row = snap.con.execute(
        "SELECT text, known_at FROM docs WHERE chunk_id = ? ORDER BY known_at DESC LIMIT 1",
        [chunk_id],
    ).fetchone()
    if row is None:
        return Evidence(kind="doc", chunk_id=chunk_id, start=start, end=end)
    text = str(row[0])
    if start < 0 or end <= start or end > len(text):
        return Evidence(kind="doc", chunk_id=chunk_id, start=start, end=end)
    span = text[start:end]
    return Evidence(
        kind="doc",
        chunk_id=chunk_id,
        start=start,
        end=end,
        span_sha256=sha256_text(span),
        text=span,
    )


def evidence_json(evidence: Evidence | None) -> str:
    if evidence is None:
        return "null"
    return canonical_json(evidence.model_dump(mode="json"))


def _q(value: str) -> str:
    return value.replace("'", "''")


def red_flag_sql(ticker: str) -> str:
    t = _q(ticker)
    pats = ["material weakness", "restatement", "going concern", "related party",
            "pledge", "auditor resignation", "qualified opinion"]
    cond = " OR ".join(f"lower(text) LIKE '%{p}%'" for p in pats)
    return (f"SELECT COUNT(*) AS red_flag_hits FROM docs WHERE ticker = '{t}' "
            f"AND ({cond}) ORDER BY red_flag_hits")


def base_rate_sql(ticker: str, horizon: int) -> str:
    t = _q(ticker)
    return (f"WITH x AS (SELECT session_date, close, LEAD(close, {int(horizon)}) OVER "
            f"(ORDER BY session_date) AS fwd FROM bars WHERE ticker = '{t}') "
            "SELECT COUNT(*) AS n, ROUND(COALESCE(SUM(CASE WHEN fwd > close THEN 1.0 "
            "ELSE 0.0 END) / NULLIF(COUNT(*), 0), 0.5), 4) AS base_rate "
            "FROM x WHERE fwd IS NOT NULL ORDER BY base_rate")


def regime_conditional_sql(ticker: str, horizon: int) -> str:
    t = _q(ticker)
    return (f"WITH r AS (SELECT session_date, close, close / NULLIF(LAG(close) OVER "
            f"(ORDER BY session_date), 0) - 1 AS ret, LEAD(close, {int(horizon)}) OVER "
            f"(ORDER BY session_date) AS fwd FROM bars WHERE ticker = '{t}'), "
            "v AS (SELECT session_date, close, fwd, STDDEV_SAMP(ret) OVER "
            "(ORDER BY session_date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS vol "
            "FROM r), b AS (SELECT session_date, close, fwd, NTILE(3) OVER "
            "(ORDER BY vol) AS vol_tercile FROM v WHERE vol IS NOT NULL) "
            "SELECT COUNT(*) AS n, ROUND(COALESCE(SUM(CASE WHEN fwd > close THEN 1.0 "
            "ELSE 0.0 END) / NULLIF(COUNT(*), 0), 0.5), 4) AS hit_rate FROM b "
            "WHERE vol_tercile = (SELECT vol_tercile FROM b ORDER BY session_date DESC "
            "LIMIT 1) AND fwd IS NOT NULL ORDER BY hit_rate")


def momentum_sql(ticker: str) -> str:
    t = _q(ticker)
    return ("SELECT ticker, ROUND(close / NULLIF(LAG(close, 20) OVER "
            "(PARTITION BY ticker ORDER BY session_date), 0) - 1, 4) AS momentum_20, "
            "ROUND(close / NULLIF(LAG(close, 63) OVER (PARTITION BY ticker "
            f"ORDER BY session_date), 0) - 1, 4) AS trend_63 FROM bars "
            f"WHERE ticker = '{t}' ORDER BY session_date DESC LIMIT 1")


def growth_sql(ticker: str) -> str:
    t = _q(ticker)
    return ("WITH f AS (SELECT period_end, value, ROW_NUMBER() OVER "
            "(PARTITION BY period_end ORDER BY known_at DESC) AS rn FROM fund WHERE "
            f"ticker = '{t}' AND concept = "
            "'RevenueFromContractWithCustomerExcludingAssessedTax'), "
            "d AS (SELECT period_end, value FROM f WHERE rn = 1), "
            "latest AS (SELECT period_end, value FROM d ORDER BY period_end DESC LIMIT 1) "
            "SELECT ROUND((SELECT value FROM latest) / NULLIF((SELECT value FROM d "
            "WHERE period_end <= (SELECT period_end - INTERVAL 330 DAY FROM latest) "
            "ORDER BY period_end DESC LIMIT 1), 0) - 1, 4) AS yoy_rev_growth "
            "ORDER BY yoy_rev_growth")


def accruals_sql(ticker: str) -> str:
    t = _q(ticker)
    return ("WITH f AS (SELECT concept, value, ROW_NUMBER() OVER "
            f"(PARTITION BY concept ORDER BY period_end DESC, known_at DESC) AS rn "
            f"FROM fund WHERE ticker = '{t}'), l AS (SELECT "
            "MAX(CASE WHEN concept='NetIncomeLoss' AND rn=1 THEN value END) AS ni, "
            "MAX(CASE WHEN concept='NetCashProvidedByUsedInOperatingActivities' "
            "AND rn=1 THEN value END) AS cfo, MAX(CASE WHEN concept='Assets' "
            "AND rn=1 THEN value END) AS assets FROM f) "
            "SELECT ROUND((ni - cfo) / NULLIF(assets, 0), 4) AS accruals "
            "FROM l ORDER BY accruals")


def receivables_sql(ticker: str) -> str:
    t = _q(ticker)
    return ("WITH f AS (SELECT concept, value, ROW_NUMBER() OVER "
            f"(PARTITION BY concept ORDER BY period_end DESC, known_at DESC) AS rn "
            f"FROM fund WHERE ticker = '{t}' AND concept IN "
            "('AccountsReceivableNetCurrent', "
            "'RevenueFromContractWithCustomerExcludingAssessedTax')) "
            "SELECT ROUND((MAX(CASE WHEN concept='AccountsReceivableNetCurrent' AND "
            "rn=1 THEN value END) / NULLIF(MAX(CASE WHEN "
            "concept='AccountsReceivableNetCurrent' AND rn=2 THEN value END), 0) - 1) - "
            "(MAX(CASE WHEN concept='RevenueFromContractWithCustomerExcludingAssessedTax' "
            "AND rn=1 THEN value END) / NULLIF(MAX(CASE WHEN "
            "concept='RevenueFromContractWithCustomerExcludingAssessedTax' AND rn=2 "
            "THEN value END), 0) - 1), 4) AS recv_minus_rev_growth "
            "FROM f ORDER BY recv_minus_rev_growth")


def drawdown_sql(ticker: str) -> str:
    t = _q(ticker)
    return ("SELECT ticker, ROUND(close / MAX(close) OVER (ORDER BY session_date "
            "ROWS BETWEEN 251 PRECEDING AND CURRENT ROW) - 1, 4) AS drawdown_252 "
            f"FROM bars WHERE ticker = '{t}' ORDER BY session_date DESC LIMIT 1")


def vol_percentile_sql(ticker: str) -> str:
    t = _q(ticker)
    return ("WITH r AS (SELECT session_date, close / NULLIF(LAG(close) OVER "
            f"(ORDER BY session_date), 0) - 1 AS ret FROM bars WHERE ticker = '{t}'), "
            "v AS (SELECT session_date, STDDEV_SAMP(ret) OVER (ORDER BY session_date "
            "ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS vol FROM r) "
            "SELECT ROUND(PERCENT_RANK() OVER (ORDER BY vol), 4) AS vol_percentile, "
            "COUNT(*) OVER () AS n FROM v WHERE vol IS NOT NULL "
            "ORDER BY session_date DESC LIMIT 1")


__all__ = [
    "accruals_sql", "base_rate_sql", "drawdown_sql", "evidence_json", "evidence_text",
    "growth_sql", "momentum_sql", "normalize_rows", "receivables_sql", "red_flag_sql",
    "regime_conditional_sql", "rows_to_text", "run_sql", "span_evidence", "sql_evidence",
    "vol_percentile_sql",
]
