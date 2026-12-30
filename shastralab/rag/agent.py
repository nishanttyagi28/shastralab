from __future__ import annotations

import hashlib
import math
import re
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel

from shastralab.config import DUCKDB_PATH, PRICES_PATH
from shastralab.governance.ledger import AuditLedger
from shastralab.quant import momentum_signal, run_backtest
from shastralab.rag.grounding import verify_claims
from shastralab.rag.hybrid import RetrievedChunk, retrieve, tokenize
from shastralab.schemas import Citation

_FORBIDDEN_SQL = re.compile(
    r"\b(?:drop|delete|insert|update|alter|create|truncate|merge|grant|revoke|attach|"
    r"detach|copy|pragma|call|execute|vacuum|export|import|install|load|replace)\b",
    re.IGNORECASE,
)
_SENTENCE_RE = re.compile(r"\s*•\s*|\s+-\s+|(?<=[.!?])\s+")
_MARKER_RE = re.compile(r"\[[^\]]+\]")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "for",
        "from",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "with",
    }
)


def _clean_value(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _validate_readonly_sql(sql: str) -> str:
    text = sql.strip()
    if not text:
        raise ValueError("SQL query is empty")
    if text.endswith(";"):
        text = text[:-1].strip()
    if ";" in text:
        raise ValueError("only a single read-only SELECT statement is allowed")
    if text.split(None, 1)[0].lower() not in {"select", "with"}:
        raise ValueError("only read-only SELECT queries are allowed")
    if _FORBIDDEN_SQL.search(text):
        raise ValueError("only read-only SELECT queries are allowed")
    return text


def tool_query_duckdb(sql: str, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    query = _validate_readonly_sql(sql)
    path = Path(db_path) if db_path is not None else DUCKDB_PATH
    conn = duckdb.connect(str(path), read_only=True)
    try:
        df = conn.execute(query).fetchdf()
    finally:
        conn.close()
    return [
        {str(k): _clean_value(v) for k, v in row.items()}
        for row in df.to_dict(orient="records")
    ]


def tool_run_backtest(
    ticker: str, prices_path: Path | str | None = None
) -> dict[str, Any]:
    path = Path(prices_path) if prices_path is not None else PRICES_PATH
    df = pd.read_parquet(path)
    df = df[df["ticker"] == ticker].sort_values("date")
    if df.empty:
        raise ValueError(f"no price rows for {ticker}")
    index = pd.to_datetime(df["date"])
    close = pd.Series(df["adj_close"].to_numpy(dtype=float), index=index, name=ticker)
    result = run_backtest(close, lambda s: momentum_signal(s, lookback=20), warmup=20)
    return {"ticker": ticker, **result.metrics.model_dump()}


def tool_fetch_forecast(
    ticker: str, db_path: Path | str | None = None
) -> dict[str, Any]:
    path = Path(db_path) if db_path is not None else DUCKDB_PATH
    if not path.exists():
        return {"ticker": ticker, "available": False, "reason": "warehouse missing"}
    conn = duckdb.connect(str(path), read_only=True)
    try:
        df = conn.execute("SELECT * FROM model_forecasts WHERE ticker = ?", [ticker]).fetchdf()
    except duckdb.Error:
        return {"ticker": ticker, "available": False, "reason": "model_forecasts unavailable"}
    finally:
        conn.close()
    if df.empty:
        return {"ticker": ticker, "available": False, "reason": "no forecast rows"}
    if "date" in df.columns:
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"] == df["date"].max()]
    rows = [
        {str(k): _clean_value(v) for k, v in row.items()}
        for row in df.to_dict(orient="records")
    ]
    as_of = rows[0].get("date") if rows else None
    return {
        "ticker": ticker,
        "available": True,
        "as_of": as_of,
        "forecasts": rows,
    }


def tool_search_filings(
    query: str, ticker: str | None = None, k: int = 3
) -> list[RetrievedChunk]:
    return retrieve(query, top_k=k, ticker=ticker)


def _best_filing_text(question: str, hits: list[RetrievedChunk], max_sentences: int = 3) -> str:
    if not hits:
        return ""
    q_tokens = {t for t in tokenize(question) if t not in _STOPWORDS}
    for hit in hits:
        scored: list[tuple[float, int, str]] = []
        for pos, raw in enumerate(_SENTENCE_RE.split(hit.text)):
            sentence = raw.strip(" -–—•")
            if len(sentence) < 12:
                continue
            sentence_tokens = {t for t in tokenize(sentence) if t not in _STOPWORDS}
            overlap = len(q_tokens & sentence_tokens)
            if overlap:
                has_number = any(ch.isdigit() for ch in sentence)
                score = overlap - 0.001 * pos + (0.05 if has_number else 0.0)
                scored.append((score, pos, sentence))
        if not scored:
            continue
        scored.sort(key=lambda t: (-t[0], t[1]))
        picked = sorted(scored[:max_sentences], key=lambda t: t[1])
        seen: set[str] = set()
        parts: list[str] = []
        for _, _, sentence in picked:
            if sentence in seen:
                continue
            seen.add(sentence)
            parts.append(f"{sentence} [{hit.chunk_id}]")
        return " ".join(parts)
    fallback = _SENTENCE_RE.split(hits[0].text)
    sentence = fallback[0].strip() if fallback else hits[0].text[:300]
    return f"{sentence} [{hits[0].chunk_id}]"


class ToolStep(BaseModel):
    tool_name: str
    status: str
    summary: str


class ResearchReport(BaseModel):
    ticker: str
    question: str
    steps: list[ToolStep]
    synthesis: str
    citations: list[Citation]
    grounded: bool
    audit_hash: str
    rag_context_hash: str


def _format_forecast(forecast: dict[str, Any]) -> str:
    rows = forecast.get("forecasts", [])
    if not rows:
        return str(forecast.get("reason", "no forecasts"))
    parts = []
    for row in rows:
        model = row.get("model", "model")
        pred = row.get("pred_return")
        if isinstance(pred, (int, float)):
            parts.append(f"{model}={float(pred):+.4f}")
    return ", ".join(parts) if parts else "forecast available"


class ResearchAgent:
    def __init__(
        self,
        db_path: Path | str | None = None,
        prices_path: Path | str | None = None,
        ledger: AuditLedger | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else DUCKDB_PATH
        self.prices_path = Path(prices_path) if prices_path is not None else PRICES_PATH
        self.ledger = ledger if ledger is not None else AuditLedger()

    def _market_step(self, ticker: str) -> tuple[ToolStep, str]:
        if self.db_path.exists():
            safe = ticker.replace("'", "''")
            try:
                rows = tool_query_duckdb(
                    "SELECT date, ticker, regime_name, probability, sigma_annual "
                    f"FROM regimes_vol WHERE ticker = '{safe}' ORDER BY date DESC LIMIT 1",
                    self.db_path,
                )
            except duckdb.Error:
                rows = []
            if rows:
                row = rows[0]
                summary = (
                    f"{row.get('date')} regime={row.get('regime_name')} "
                    f"p={row.get('probability')} sigma={row.get('sigma_annual')}"
                )
                return ToolStep(tool_name="query_duckdb", status="ok", summary=summary), summary
        if self.prices_path.exists():
            df = pd.read_parquet(self.prices_path)
            sub = df[df["ticker"] == ticker].sort_values("date")
            if not sub.empty:
                close = sub["adj_close"].astype(float)
                ret_20d = (
                    float(close.iloc[-1] / close.iloc[-21] - 1.0) if len(close) > 20 else 0.0
                )
                last_date = pd.Timestamp(sub["date"].iloc[-1]).date().isoformat()
                summary = (
                    f"{last_date} close={float(close.iloc[-1]):.2f} ret_20d={ret_20d:+.4f} "
                    "(prices.parquet fallback)"
                )
                return ToolStep(tool_name="query_duckdb", status="ok", summary=summary), summary
        summary = "warehouse and prices parquet unavailable"
        return ToolStep(tool_name="query_duckdb", status="unavailable", summary=summary), summary

    def research(self, ticker: str, question: str) -> ResearchReport:
        steps: list[ToolStep] = []

        market_step, market_summary = self._market_step(ticker)
        steps.append(market_step)

        try:
            backtest = tool_run_backtest(ticker, self.prices_path)
            backtest_summary = (
                f"sharpe={backtest['sharpe']:.4f} return={backtest['total_return']:.4f} "
                f"max_dd={backtest['max_drawdown']:.4f}"
            )
            steps.append(ToolStep(tool_name="run_backtest", status="ok", summary=backtest_summary))
        except (FileNotFoundError, OSError, ValueError) as exc:
            backtest_summary = f"backtest unavailable: {exc}"
            steps.append(
                ToolStep(tool_name="run_backtest", status="unavailable", summary=backtest_summary)
            )

        forecast = tool_fetch_forecast(ticker, self.db_path)
        forecast_summary = _format_forecast(forecast)
        forecast_status = "ok" if forecast.get("available") else "unavailable"
        steps.append(
            ToolStep(
                tool_name="fetch_forecast", status=forecast_status, summary=forecast_summary
            )
        )

        hits = tool_search_filings(question, ticker, k=3)
        if hits:
            rag_text = _best_filing_text(question, hits)
            grounding = verify_claims(_MARKER_RE.sub("", rag_text), [h.text for h in hits])
            grounded = bool(rag_text) and grounding.grounded
            citations = [h.citation() for h in hits]
            rag_context_hash = hashlib.sha256(
                "\n".join(f"{h.chunk_id}:{h.text}" for h in hits).encode("utf-8")
            ).hexdigest()
            steps.append(
                ToolStep(
                    tool_name="search_filings",
                    status="ok",
                    summary=f"{len(hits)} chunks; top={hits[0].chunk_id}",
                )
            )
            steps.append(
                ToolStep(
                    tool_name="verify_grounding",
                    status="ok",
                    summary=(
                        f"accuracy={grounding.accuracy:.4f} "
                        f"unsupported={len(grounding.unsupported)}"
                    ),
                )
            )
        else:
            rag_text = ""
            grounded = False
            citations = []
            rag_context_hash = hashlib.sha256(b"").hexdigest()
            steps.append(
                ToolStep(
                    tool_name="search_filings",
                    status="unavailable",
                    summary=f"no filing chunks for {ticker}",
                )
            )
            steps.append(
                ToolStep(
                    tool_name="verify_grounding",
                    status="unavailable",
                    summary="no citations to verify",
                )
            )

        synthesis_lines = [
            f"{ticker} research synthesis",
            f"Question: {question}",
            f"Market/regime: {market_summary}",
            f"Backtest: {backtest_summary}",
            f"Forecast: {forecast_summary}",
        ]
        if rag_text:
            synthesis_lines.append(f"Filing evidence: {rag_text}")
        synthesis = "\n".join(synthesis_lines)

        payload: dict[str, object] = {
            "ticker": ticker,
            "question": question,
            "steps": [
                {"tool_name": s.tool_name, "status": s.status, "summary": s.summary}
                for s in steps
            ],
            "grounded": grounded,
            "rag_context_hash": rag_context_hash,
            "citations": [c.chunk_id for c in citations],
            "as_of": datetime.now(UTC).date().isoformat(),
        }
        event = self.ledger.append("research-agent", "rag_research", payload)
        steps.append(
            ToolStep(
                tool_name="audit_ledger",
                status="ok",
                summary=f"seq={event.seq} hash={event.hash[:12]}",
            )
        )
        return ResearchReport(
            ticker=ticker,
            question=question,
            steps=steps,
            synthesis=synthesis,
            citations=citations,
            grounded=grounded,
            audit_hash=event.hash,
            rag_context_hash=rag_context_hash,
        )
