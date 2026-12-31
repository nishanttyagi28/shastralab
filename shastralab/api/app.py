from __future__ import annotations

import math
import re
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any

import duckdb
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from shastralab.api import v4, v5
from shastralab.config import ALL_TICKERS, DATA_DIR, ROOT
from shastralab.config import asset_class as ticker_asset_class
from shastralab.evals.suite import AgentConfig, generate_answer
from shastralab.governance import experiments
from shastralab.governance.ledger import AuditLedger
from shastralab.governance.provenance import DecisionProvenance
from shastralab.models.kronos import kronos_available
from shastralab.rag.agent import ResearchAgent
from shastralab.rag.grounding import verify_claims
from shastralab.rag.hybrid import default_retriever
from shastralab.schemas import AssetClass, Citation, ExperimentRun, QuantileForecast

WAREHOUSE_NAME = "shastralab.duckdb"
LEDGER_NAME = "audit_ledger.sqlite"
EXPERIMENTS_NAME = "experiments.sqlite"
_MARKER_RE = re.compile(r"\[[^\]]+\]")
_PORTFOLIO_METHODS = ("hrp", "risk_parity", "turnover_penalized")


class Store:
    def __init__(self, data_dir: Path | str) -> None:
        self.data_dir = Path(data_dir)
        self.warehouse = self.data_dir / WAREHOUSE_NAME
        self.ledger_path = self.data_dir / LEDGER_NAME
        self.experiments_path = self.data_dir / EXPERIMENTS_NAME

    def ensure_warehouse(self) -> None:
        if not self.warehouse.exists():
            raise HTTPException(
                status_code=503,
                detail="warehouse not built; run python -m shastralab.pipeline",
            )

    def query(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        self.ensure_warehouse()
        conn = duckdb.connect(str(self.warehouse), read_only=True)
        try:
            return conn.execute(sql, params or []).fetchdf()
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
    version: str
    warehouse_ready: bool
    ledger_ready: bool
    counts: dict[str, int]
    kronos_available: bool
    ledger_chain_ok: bool
    warehouse_updated_at: datetime | None
    last_pipeline_run: str | None
    asset_count: int
    eval_summary: dict[str, float] | None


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


class UniverseRow(BaseModel):
    ticker: str
    asset_class: str
    exchange: str
    currency: str


class ResearchAgentRequest(BaseModel):
    question: str = Field(min_length=1)
    ticker: str | None = None
    max_steps: int = Field(default=4, ge=1, le=20)


class ResearchAgentResponse(BaseModel):
    answer: str
    citations: list[Citation]
    steps: list[dict[str, Any]]
    faithfulness: float
    provenance_hash: str


class ProvenanceOut(DecisionProvenance):
    chain_ok: bool


def get_store(request: Request) -> Store:
    store: Store = request.app.state.store
    return store


StoreDep = Annotated[Store, Depends(get_store)]


def _metric_value(value: Any) -> float | int | None:
    cleaned = _clean(value)
    if isinstance(cleaned, (float, int)):
        return cleaned
    return None


def _filter_asset_class(df: pd.DataFrame, asset_class: AssetClass | None) -> pd.DataFrame:
    if asset_class is None or df.empty or "ticker" not in df.columns:
        return df
    mask = df["ticker"].astype(str).map(lambda t: ticker_asset_class(t) == asset_class)
    return df.loc[mask].reset_index(drop=True)


def create_app(data_dir: Path | str | None = None) -> FastAPI:
    app = FastAPI(title="ShastraLab API", version="0.3.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    app.state.store = Store(data_dir if data_dir is not None else DATA_DIR)

    @app.get("/health", response_model=HealthResponse)
    def health(store: StoreDep) -> HealthResponse:
        warehouse_ready = store.warehouse.exists()
        counts: dict[str, int] = {}
        last_pipeline_run: str | None = None
        asset_count = len(ALL_TICKERS)
        eval_summary: dict[str, float] | None = None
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
            assets = store.query("SELECT COUNT(DISTINCT ticker) AS n FROM backtest_daily").iloc[0]
            asset_count = int(assets["n"])
            ts = store.query("SELECT MAX(timestamp) AS ts FROM audit_events").iloc[0]["ts"]
            if ts is not None and not pd.isna(ts):
                last_pipeline_run = pd.Timestamp(ts).isoformat()
            if counts["agent_eval_cases"]:
                row = store.query(
                    "SELECT AVG(faithfulness) AS faithfulness, "
                    "AVG(citation_precision) AS citation_precision, "
                    "AVG(numerical_grounding_accuracy) AS numerical_grounding_accuracy "
                    "FROM agent_eval_cases"
                ).iloc[0]
                eval_summary = {
                    key: float(row[key])
                    for key in (
                        "faithfulness",
                        "citation_precision",
                        "numerical_grounding_accuracy",
                    )
                }
        ledger_ready = store.ledger_path.exists()
        ledger_chain_ok = False
        if ledger_ready:
            ledger = AuditLedger(store.ledger_path)
            ledger_chain_ok = ledger.verify_chain()
            if last_pipeline_run is None:
                events = ledger.events()
                if events:
                    last_pipeline_run = max(e.timestamp for e in events).isoformat()
        updated_at = (
            datetime.fromtimestamp(store.warehouse.stat().st_mtime, UTC)
            if warehouse_ready
            else None
        )
        return HealthResponse(
            status="ok",
            version=app.version,
            warehouse_ready=warehouse_ready,
            ledger_ready=ledger_ready,
            counts=counts,
            kronos_available=bool(kronos_available()),
            ledger_chain_ok=ledger_chain_ok,
            warehouse_updated_at=updated_at,
            last_pipeline_run=last_pipeline_run,
            asset_count=asset_count,
            eval_summary=eval_summary,
        )

    @app.get("/api/v1/universe", response_model=list[UniverseRow])
    def universe(
        store: StoreDep, asset_class: AssetClass | None = None
    ) -> list[UniverseRow]:
        df = store.query(
            "SELECT ticker, asset_class, exchange, currency FROM dim_ticker "
            "WHERE ticker <> 'PORTFOLIO' ORDER BY ticker"
        )
        if asset_class is not None:
            df = df.loc[df["asset_class"].astype(str) == asset_class]
        return [
            UniverseRow(
                ticker=str(row["ticker"]),
                asset_class=str(row["asset_class"]),
                exchange=str(row["exchange"]),
                currency=str(row["currency"]),
            )
            for row in df.to_dict(orient="records")
        ]

    @app.get("/api/v1/quant/cpcv")
    def quant_cpcv(store: StoreDep) -> list[dict[str, Any]]:
        return _records(store.query("SELECT * FROM fact_cpcv_summary ORDER BY strategy"))

    @app.get("/api/v1/portfolio/weights")
    def portfolio_weights(
        store: StoreDep,
        method: str = Query(default="hrp"),
        asset_class: AssetClass | None = None,
    ) -> list[dict[str, Any]]:
        store.ensure_warehouse()
        if method not in _PORTFOLIO_METHODS:
            raise HTTPException(status_code=404, detail=f"unknown portfolio method {method}")
        latest = store.query(
            "SELECT MAX(date) AS d FROM fact_portfolio_weights WHERE method = ?", [method]
        ).iloc[0]["d"]
        if latest is None or pd.isna(latest):
            return []
        df = store.query(
            "SELECT date, method, ticker, weight FROM fact_portfolio_weights "
            "WHERE method = ? AND date = ? ORDER BY ticker",
            [method, pd.Timestamp(latest).date()],
        )
        df = _filter_asset_class(df, asset_class)
        return _records(df)

    @app.get("/api/v1/models/quantile", response_model=list[QuantileForecast])
    def model_quantile(
        store: StoreDep,
        ticker: str | None = None,
        model: str | None = None,
    ) -> list[QuantileForecast]:
        clauses: list[str] = []
        params: list[Any] = []
        if ticker is not None:
            clauses.append("ticker = ?")
            params.append(ticker)
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        sql = "SELECT * FROM fact_quantile_forecasts"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY date, ticker, model"
        df = store.query(sql, params)
        out: list[QuantileForecast] = []
        for row in df.to_dict(orient="records"):
            vals = [
                _clean(row.get(k)) for k in ("pred_return", "q10", "q50", "q90")
            ]
            if any(v is None for v in vals):
                continue
            pred, q10, q50, q90 = (float(v) for v in vals)
            n_samples = _clean(row.get("n_samples"))
            out.append(
                QuantileForecast(
                    ticker=str(row["ticker"]),
                    as_of=pd.Timestamp(row["date"]).date(),
                    horizon_days=int(row["horizon_days"]),
                    model=str(row["model"]),
                    pred_return=pred,
                    q10=q10,
                    q50=q50,
                    q90=q90,
                    n_samples=int(n_samples) if n_samples is not None else None,
                )
            )
        return out

    @app.get("/api/v1/models/benchmark")
    def model_benchmark(store: StoreDep) -> list[dict[str, Any]]:
        return _records(store.query("SELECT * FROM fact_model_benchmark ORDER BY model"))

    @app.get("/api/v1/market/correlation")
    def market_correlation(
        store: StoreDep, freq: str = Query(default="W-FRI")
    ) -> list[dict[str, Any]]:
        latest = store.query(
            "SELECT MAX(date) AS d FROM fact_cross_asset_corr WHERE freq = ?", [freq]
        ).iloc[0]["d"]
        if latest is None or pd.isna(latest):
            return []
        df = store.query(
            "SELECT date, ticker_a, ticker_b, freq, \"window\", corr FROM fact_cross_asset_corr "
            "WHERE freq = ? AND date = ? ORDER BY ticker_a, ticker_b",
            [freq, pd.Timestamp(latest).date()],
        )
        return _records(df)

    @app.post("/api/v1/research/agent", response_model=ResearchAgentResponse)
    def research_agent(
        payload: ResearchAgentRequest, store: StoreDep
    ) -> ResearchAgentResponse:
        if payload.ticker and ticker_asset_class(payload.ticker) == "crypto":
            raise HTTPException(status_code=422, detail="filing research is equity-only")
        store.ensure_warehouse()
        ticker = payload.ticker or "TCS.NS"
        agent = ResearchAgent(
            db_path=store.warehouse,
            prices_path=store.data_dir / "raw" / "prices.parquet",
            ledger=AuditLedger(store.ledger_path),
        )
        report = agent.research(ticker, payload.question)
        retriever = default_retriever()
        chunks_by_id = {c.chunk_id: c for c in retriever.chunks}
        cited_texts = [
            chunks_by_id[c.chunk_id].text
            for c in report.citations
            if c.chunk_id in chunks_by_id
        ]
        if cited_texts:
            verification = verify_claims(_MARKER_RE.sub("", report.synthesis), cited_texts)
            faithfulness = float(verification.accuracy)
        else:
            faithfulness = 1.0 if report.grounded else 0.0
        return ResearchAgentResponse(
            answer=report.synthesis,
            citations=report.citations,
            steps=[s.model_dump() for s in report.steps[: payload.max_steps]],
            faithfulness=faithfulness,
            provenance_hash=report.audit_hash,
        )

    @app.get("/api/v1/governance/drift")
    def governance_drift(
        store: StoreDep, alerts_only: bool = Query(default=True)
    ) -> list[dict[str, Any]]:
        sql = "SELECT date, feature, metric, value, threshold, alert FROM fact_drift"
        if alerts_only:
            sql += " WHERE alert = TRUE"
        sql += " ORDER BY date, feature, metric"
        return _records(store.query(sql))

    @app.get(
        "/api/v1/governance/provenance/{decision_id}", response_model=ProvenanceOut
    )
    def governance_provenance(decision_id: str, store: StoreDep) -> ProvenanceOut:
        store.ensure_warehouse()
        if not store.ledger_path.exists():
            raise HTTPException(status_code=404, detail="decision not found")
        ledger = AuditLedger(store.ledger_path)
        found: DecisionProvenance | None = None
        for event in ledger.events():
            if event.action != "decision_provenance":
                continue
            payload = dict(event.payload)
            signal_id = str(payload.get("signal_id", ""))
            if signal_id != decision_id and event.hash != decision_id:
                continue
            payload["ledger_seq"] = event.seq
            payload["ledger_hash"] = event.hash
            found = DecisionProvenance.model_validate(payload)
            break
        if found is None:
            raise HTTPException(status_code=404, detail="decision not found")
        return ProvenanceOut(**found.model_dump(), chain_ok=ledger.verify_chain())

    @app.get("/api/v1/experiments", response_model=list[ExperimentRun])
    def list_experiments(
        store: StoreDep,
        kind: str | None = None,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> list[ExperimentRun]:
        store.ensure_warehouse()
        if not store.experiments_path.exists():
            return []
        return experiments.list_runs(
            kind=kind, limit=limit, path=store.experiments_path
        )

    @app.get("/api/v1/experiments/{run_id}", response_model=ExperimentRun)
    def get_experiment(run_id: str, store: StoreDep) -> ExperimentRun:
        store.ensure_warehouse()
        if not store.experiments_path.exists():
            raise HTTPException(status_code=404, detail="run not found")
        run = experiments.get_run(run_id, path=store.experiments_path)
        if run is None:
            raise HTTPException(status_code=404, detail="run not found")
        return run

    @app.get("/api/v1/quant/backtest", response_model=QuantBacktestResponse)
    def quant_backtest(
        store: StoreDep,
        ticker: str = Query(default="PORTFOLIO"),
        asset_class: AssetClass | None = None,
    ) -> QuantBacktestResponse:
        metrics_df = store.query("SELECT * FROM quant_metrics ORDER BY ticker")
        if metrics_df.empty:
            raise HTTPException(status_code=404, detail="no backtest metrics available")
        metrics_df = _filter_asset_class(metrics_df, asset_class)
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
        if asset_class is not None:
            regimes_df = regimes_df.loc[
                regimes_df["ticker"].astype(str).map(
                    lambda t: ticker_asset_class(t) == asset_class
                )
            ].reset_index(drop=True)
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
    def model_forecasts(
        store: StoreDep, asset_class: AssetClass | None = None
    ) -> ModelForecastsResponse:
        fdf = store.query("SELECT * FROM model_forecasts ORDER BY date, ticker, model")
        mdf = store.query("SELECT * FROM model_metrics ORDER BY ticker, model, target")
        fdf = _filter_asset_class(fdf, asset_class)
        mdf = _filter_asset_class(mdf, asset_class)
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

    app.include_router(v4.router)
    app.include_router(v4.ws_router)
    app.include_router(v5.router)
    cockpit_dir = ROOT / "cockpit"
    if cockpit_dir.exists():
        app.mount("/cockpit", StaticFiles(directory=str(cockpit_dir), html=True), name="cockpit")
    return app


app = create_app()
