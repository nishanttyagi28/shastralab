from __future__ import annotations

import math
import re
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any

import duckdb
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from arthaquant.config import DATA_DIR
from arthaquant.evals.suite import AgentConfig, generate_answer
from arthaquant.governance.ledger import AuditLedger
from arthaquant.rag.grounding import verify_claims
from arthaquant.rag.hybrid import default_retriever

WAREHOUSE_NAME = "arthaquant.duckdb"
LEDGER_NAME = "audit_ledger.sqlite"
_MARKER_RE = re.compile(r"\[[^\]]+\]")


class Store:
    def __init__(self, data_dir: Path | str) -> None:
        self.data_dir = Path(data_dir)
        self.warehouse = self.data_dir / WAREHOUSE_NAME
        self.ledger_path = self.data_dir / LEDGER_NAME

    def query(self, sql: str) -> pd.DataFrame:
        if not self.warehouse.exists():
            raise HTTPException(
                status_code=503,
                detail="warehouse not built; run python -m arthaquant.pipeline",
            )
        conn = duckdb.connect(str(self.warehouse), read_only=True)
        try:
            return conn.execute(sql).fetchdf()
        finally:
            conn.close()


def _clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return None if not math.isfinite(f) else f
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if value is pd.NaT:
        return None
    return value


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(k): _clean(v) for k, v in row.items()} for row in df.to_dict(orient="records")
    ]


class HealthResponse(BaseModel):
    status: str
    warehouse_ready: bool
    ledger_ready: bool
    counts: dict[str, int]


class RegimeSummary(BaseModel):
    labeled_rows: int
    counts: dict[str, int]
    latest_by_ticker: dict[str, dict[str, Any]]


class QuantBacktestResponse(BaseModel):
    ticker: str
    as_of: date | None
    metrics: dict[str, float | int | None]
    by_ticker: dict[str, dict[str, float | int | None]]
    regimes: RegimeSummary


class ForecastRow(BaseModel):
    date: date | None
    ticker: str
    horizon_days: int
    model: str
    pred_return: float | None
    pred_rv: float | None


class ModelForecastsResponse(BaseModel):
    forecasts: list[ForecastRow]
    validation: dict[str, dict[str, dict[str, dict[str, float | int | None]]]]


class RagQueryRequest(BaseModel):
    query: str = Field(min_length=1)
    ticker: str | None = None
    top_k: int = Field(default=5, ge=1, le=10)


class RagCitation(BaseModel):
    chunk_id: str
    ticker: str
    source: str
    url: str
    score: float


class RagQueryResponse(BaseModel):
    query: str
    ticker: str | None
    answer: str
    citations: list[RagCitation]
    grounded: bool
    grounding_accuracy: float
    unsupported_numbers: list[str]
    audit_seq: int


class EvalConfigOut(BaseModel):
    name: str
    model: str
    aggregate: dict[str, float]
    drift_vs_baseline: dict[str, float]


class EvalsSummaryResponse(BaseModel):
    generated_at: str
    baseline: str
    corpus: dict[str, int]
    configs: dict[str, EvalConfigOut]


class AuditEventOut(BaseModel):
    seq: int
    timestamp: str
    actor: str
    action: str
    payload: dict[str, object]
    prev_hash: str
    hash: str


class AuditResponse(BaseModel):
    chain_valid: bool
    n_events: int
    recent: list[AuditEventOut]


def get_store(request: Request) -> Store:
    store: Store = request.app.state.store
    return store


StoreDep = Annotated[Store, Depends(get_store)]


def _metric_value(value: Any) -> float | int | None:
    cleaned = _clean(value)
    if isinstance(cleaned, (float, int)):
        return cleaned
    return None


def create_app(data_dir: Path | str | None = None) -> FastAPI:
    app = FastAPI(title="ArthaQuant API", version="0.1.0")
    app.state.store = Store(data_dir if data_dir is not None else DATA_DIR)

    @app.get("/health", response_model=HealthResponse)
    def health(store: StoreDep) -> HealthResponse:
        warehouse_ready = store.warehouse.exists()
        counts: dict[str, int] = {}
        if warehouse_ready:
            tables = {
                "backtest_daily": "backtest_daily",
                "regimes_vol": "regimes_vol",
                "model_forecasts": "model_forecasts",
                "agent_eval_cases": "agent_eval_cases",
                "audit_events": "audit_events",
            }
            for key, table in tables.items():
                row = store.query(f"SELECT COUNT(*) AS n FROM {table}").iloc[0]
                counts[key] = int(row["n"])
        return HealthResponse(
            status="ok",
            warehouse_ready=warehouse_ready,
            ledger_ready=store.ledger_path.exists(),
            counts=counts,
        )

    @app.get("/api/v1/quant/backtest", response_model=QuantBacktestResponse)
    def quant_backtest(
        store: StoreDep, ticker: str = Query(default="PORTFOLIO")
    ) -> QuantBacktestResponse:
        metrics_df = store.query("SELECT * FROM quant_metrics ORDER BY ticker")
        if metrics_df.empty:
            raise HTTPException(status_code=404, detail="no backtest metrics available")
        by_ticker: dict[str, dict[str, float | int | None]] = {}
        for row in metrics_df.to_dict(orient="records"):
            name = str(row["ticker"])
            by_ticker[name] = {
                str(k): _metric_value(v) for k, v in row.items() if str(k) != "ticker"
            }
        if ticker not in by_ticker:
            raise HTTPException(status_code=404, detail=f"unknown ticker {ticker}")
        daily = store.query("SELECT MAX(date) AS as_of FROM backtest_daily")
        raw_as_of = daily.iloc[0]["as_of"]
        as_of = (
            pd.Timestamp(raw_as_of).date()
            if raw_as_of is not None and not pd.isna(raw_as_of)
            else None
        )
        regimes_df = store.query("SELECT * FROM regimes_vol")
        counts = {
            str(k): int(v)
            for k, v in regimes_df["regime_name"].value_counts().sort_index().items()
        }
        latest = regimes_df.sort_values("date").groupby("ticker").tail(1)
        latest_by_ticker: dict[str, dict[str, Any]] = {}
        for row in latest.to_dict(orient="records"):
            latest_by_ticker[str(row["ticker"])] = {
                "date": _clean(row["date"]),
                "regime": int(row["regime"]),
                "regime_name": str(row["regime_name"]),
                "probability": float(row["probability"]),
                "sigma_annual": _clean(row.get("sigma_annual")),
            }
        return QuantBacktestResponse(
            ticker=ticker,
            as_of=as_of,
            metrics=by_ticker[ticker],
            by_ticker=by_ticker,
            regimes=RegimeSummary(
                labeled_rows=int(len(regimes_df)),
                counts=counts,
                latest_by_ticker=latest_by_ticker,
            ),
        )

    @app.get("/api/v1/models/forecasts", response_model=ModelForecastsResponse)
    def model_forecasts(store: StoreDep) -> ModelForecastsResponse:
        fdf = store.query("SELECT * FROM model_forecasts ORDER BY date, ticker, model")
        mdf = store.query("SELECT * FROM model_metrics ORDER BY ticker, model, target")
        forecast_rows = [
            ForecastRow(
                date=pd.Timestamp(row["date"]).date() if row.get("date") is not None else None,
                ticker=str(row["ticker"]),
                horizon_days=int(row["horizon_days"]),
                model=str(row["model"]),
                pred_return=_clean(row.get("pred_return")),
                pred_rv=_clean(row.get("pred_rv")),
            )
            for row in fdf.to_dict(orient="records")
        ]
        validation: dict[str, dict[str, dict[str, dict[str, float | int | None]]]] = {}
        for row in mdf.to_dict(orient="records"):
            validation.setdefault(str(row["ticker"]), {}).setdefault(
                str(row["model"]), {}
            )[str(row["target"])] = {
                "rmse": _clean(row.get("rmse")),
                "mae": _clean(row.get("mae")),
                "dir_acc": _clean(row.get("dir_acc")),
                "ic": _clean(row.get("ic")),
                "n_val": _clean(row.get("n_val")),
                "n_folds": _clean(row.get("n_folds")),
            }
        return ModelForecastsResponse(forecasts=forecast_rows, validation=validation)

    @app.post("/api/v1/rag/query", response_model=RagQueryResponse)
    def rag_query(payload: RagQueryRequest, store: StoreDep) -> RagQueryResponse:
        retriever = default_retriever()
        config = AgentConfig(
            name="api-rag",
            model="extractive-template-v1",
            prompt="Answer only with exact figures from the cited filing excerpts.",
            top_k=payload.top_k,
            max_sentences=3,
        )
        answer = generate_answer(payload.query, retriever, config, ticker=payload.ticker)
        chunks_by_id = {c.chunk_id: c for c in retriever.chunks}
        hits = retriever.retrieve(payload.query, top_k=payload.top_k, ticker=payload.ticker)
        hit_scores = {h.chunk_id: max(h.score, 0.0) for h in hits}
        cited_texts = [
            chunks_by_id[cid].text for cid in answer.citations if cid in chunks_by_id
        ]
        answer_text = _MARKER_RE.sub("", answer.text).strip()
        report = verify_claims(answer_text, cited_texts)
        grounded = bool(answer_text) and report.grounded
        unsupported = [c.raw for c in report.unsupported]
        citations = []
        for cid in answer.citations:
            chunk = chunks_by_id.get(cid)
            if chunk is None:
                continue
            citations.append(
                RagCitation(
                    chunk_id=chunk.chunk_id,
                    ticker=chunk.ticker,
                    source=chunk.source,
                    url=chunk.url,
                    score=float(hit_scores.get(cid, 0.0)),
                )
            )
        ledger = AuditLedger(store.ledger_path)
        event = ledger.append(
            "api",
            "rag.query",
            {
                "query": payload.query,
                "ticker": payload.ticker,
                "top_k": payload.top_k,
                "citations": [c.chunk_id for c in citations],
                "grounded": grounded,
                "grounding_accuracy": float(report.accuracy),
                "unsupported_numbers": unsupported,
            },
        )
        return RagQueryResponse(
            query=payload.query,
            ticker=payload.ticker,
            answer=answer.text,
            citations=citations,
            grounded=grounded,
            grounding_accuracy=float(report.accuracy),
            unsupported_numbers=unsupported,
            audit_seq=event.seq,
        )

    @app.get("/api/v1/evals/summary", response_model=EvalsSummaryResponse)
    def evals_summary(store: StoreDep) -> EvalsSummaryResponse:
        meta_df = store.query("SELECT * FROM agent_eval_meta")
        configs_df = store.query("SELECT * FROM agent_eval_configs ORDER BY config")
        if meta_df.empty or configs_df.empty:
            raise HTTPException(status_code=404, detail="no evaluation report available")
        meta = meta_df.iloc[0]
        metric_names = (
            "faithfulness",
            "citation_precision",
            "citation_recall",
            "numerical_grounding_accuracy",
            "answer_relevance",
        )
        configs: dict[str, EvalConfigOut] = {}
        for row in configs_df.to_dict(orient="records"):
            name = str(row["config"])
            configs[name] = EvalConfigOut(
                name=name,
                model=str(row["model"]),
                aggregate={m: float(row[m]) for m in metric_names},
                drift_vs_baseline={
                    m: float(row.get(f"drift_{m}", 0.0)) for m in metric_names
                },
            )
        return EvalsSummaryResponse(
            generated_at=str(meta["generated_at"]),
            baseline=str(meta["baseline"]),
            corpus={"chunks": int(meta["chunks"]), "cases": int(meta["cases"])},
            configs=configs,
        )

    @app.get("/api/v1/governance/audit", response_model=AuditResponse)
    def governance_audit(
        store: StoreDep, limit: int = Query(default=20, ge=1, le=200)
    ) -> AuditResponse:
        ledger = AuditLedger(store.ledger_path)
        events = ledger.events()
        recent = list(reversed(events[-limit:]))
        return AuditResponse(
            chain_valid=ledger.verify_chain(),
            n_events=len(events),
            recent=[
                AuditEventOut(
                    seq=ev.seq,
                    timestamp=ev.timestamp.isoformat(),
                    actor=ev.actor,
                    action=ev.action,
                    payload=dict(ev.payload),
                    prev_hash=ev.prev_hash,
                    hash=ev.hash,
                )
                for ev in recent
            ],
        )

    return app


app = create_app()
