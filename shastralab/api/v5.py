"""ShastraLab v5 API: regime-switching factor-neutral optimizer and backtests."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from shastralab import config
from shastralab.api.v4_common import DEFAULT_AS_OF
from shastralab.api.v4_common import utc as _utc
from shastralab.governance.ledger import AuditLedger, PolicyViolation
from shastralab.paper.broker import SimulatedBroker
from shastralab.paper.scheduler import (
    RunReceipt,
    list_runs,
    refresh_offline,
    run_once,
)
from shastralab.pit import snapshot
from shastralab.quant.backtest import compute_metrics
from shastralab.quant.event_backtest import Execution
from shastralab.quant.execution import EPS
from shastralab.quant.portfolio import NeutralConfig, NeutralResult
from shastralab.quant.stats import sharpe_ratio
from shastralab.quant.walkforward import walk_forward_evaluate
from shastralab.schemas import BacktestMetrics
from shastralab.strategy import (
    StrategySpec,
    backtest_spec,
    market_panel,
    optimize,
    strategy_sha256,
)

router = APIRouter(prefix="/api/v5", tags=["v5"])


@contextmanager
def _http_errors() -> Iterator[None]:
    try:
        yield
    except PolicyViolation as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class OptimizeRequest(BaseModel):
    as_of: datetime = DEFAULT_AS_OF
    spec: StrategySpec = StrategySpec()
    prev_weights: dict[str, float] = Field(default_factory=dict)


class OptimizeResponse(NeutralResult):
    as_of: datetime
    snapshot_hash: str
    sectors: dict[str, str]


class BacktestRequest(BaseModel):
    as_of: datetime = DEFAULT_AS_OF
    spec: StrategySpec = StrategySpec(rebalance_every=21)
    execution: Execution = "next_open"


class BacktestResponse(BaseModel):
    as_of: datetime
    snapshot_hash: str
    strategy_sha256: str
    metrics: BacktestMetrics
    equity: list[tuple[str, float]]
    n_fills: int
    n_partial: int
    total_cost: float


class WalkForwardRequest(BaseModel):
    as_of: datetime = DEFAULT_AS_OF
    spec: StrategySpec = StrategySpec(rebalance_every=21)
    risk_aversions: list[Annotated[float, Field(gt=0, le=100)]] = Field(
        default=[0.5, 1.0, 2.0], min_length=2, max_length=4
    )
    n_splits: int = Field(default=4, ge=2, le=10)
    purge: int = Field(default=5, ge=0, le=60)
    embargo: int = Field(default=5, ge=0, le=60)


class WalkForwardResponse(BaseModel):
    as_of: datetime
    snapshot_hash: str
    selected: list[str]
    is_sharpe: list[dict[str, float]]
    oos_sharpe: list[dict[str, float]]
    oos_sharpe_stitched: float
    pbo: float


class RunRequest(BaseModel):
    as_of: datetime
    receipt_hash: str
    spec: StrategySpec = StrategySpec()


class RunResponse(BaseModel):
    run_hash: str
    receipt: RunReceipt


@router.post("/portfolio/optimize", response_model=OptimizeResponse)
def optimize_portfolio(req: OptimizeRequest) -> OptimizeResponse:
    with _http_errors(), snapshot.freeze(_utc(req.as_of)) as snap:
        panel = market_panel(snapshot.bars_tr(snap, req.spec.tickers), req.spec.tickers)
        result = optimize(panel.close, req.spec, req.prev_weights or None)
        return OptimizeResponse(
            **result.model_dump(),
            as_of=snap.as_of,
            snapshot_hash=snap.hash,
            sectors=dict(req.spec.sectors),
        )


def _require_endpoint_cost_guard(spec: StrategySpec) -> None:
    if spec.name == "regime_neutral" and spec.rebalance_every < 10:
        raise ValueError("regime_neutral requires rebalance_every >= 10")


@router.post("/backtest/event", response_model=BacktestResponse)
def backtest_event(req: BacktestRequest) -> BacktestResponse:
    with _http_errors(), snapshot.freeze(_utc(req.as_of)) as snap:
        _require_endpoint_cost_guard(req.spec)
        bars = snapshot.bars_tr(snap, req.spec.tickers)
        result = backtest_spec(bars, req.spec, execution=req.execution)
        start = req.spec.warmup
        net = result.net_returns.iloc[start:]
        gross = result.weights.abs().sum(axis=1).iloc[start:]
        metrics = compute_metrics(
            net,
            net[gross > EPS],
            n_trades=len({f.ts for f in result.fills}),
        )
        equity = [
            (pd.Timestamp(ts).strftime("%Y-%m-%d"), float(value))
            for ts, value in result.nav.iloc[start:].items()
        ]
        return BacktestResponse(
            as_of=snap.as_of,
            snapshot_hash=snap.hash,
            strategy_sha256=strategy_sha256(req.spec),
            metrics=metrics,
            equity=equity,
            n_fills=len(result.fills),
            n_partial=sum(1 for fill in result.fills if fill.partial),
            total_cost=float(result.costs.sum()),
        )


@router.post("/cv/walk-forward", response_model=WalkForwardResponse)
def walk_forward(req: WalkForwardRequest) -> WalkForwardResponse:
    with _http_errors(), snapshot.freeze(_utc(req.as_of)) as snap:
        _require_endpoint_cost_guard(req.spec)
        if req.spec.name != "regime_neutral":
            raise ValueError("walk-forward requires a regime_neutral strategy")
        bars = snapshot.bars_tr(snap, req.spec.tickers)
        dump = req.spec.optimizer.model_dump()
        returns: dict[str, pd.Series] = {}
        for aversion in req.risk_aversions:
            optimizer = NeutralConfig.model_validate(
                {**dump, "risk_aversion": aversion}
            )
            candidate = StrategySpec(
                name=req.spec.name,
                sectors=dict(req.spec.sectors),
                optimizer=optimizer,
                rebalance_every=req.spec.rebalance_every,
            )
            result = backtest_spec(bars, candidate)
            returns[f"ra={aversion:g}"] = result.net_returns.iloc[req.spec.warmup :]
        wf = walk_forward_evaluate(
            returns,
            n_splits=req.n_splits,
            purge=req.purge,
            embargo=req.embargo,
        )
        return WalkForwardResponse(
            as_of=snap.as_of,
            snapshot_hash=snap.hash,
            selected=wf.selected,
            is_sharpe=[
                {str(k): float(v) for k, v in row.items()}
                for row in wf.is_sharpe.to_dict(orient="records")
            ],
            oos_sharpe=[
                {str(k): float(v) for k, v in row.items()}
                for row in wf.oos_sharpe.to_dict(orient="records")
            ],
            oos_sharpe_stitched=float(sharpe_ratio(wf.oos_returns)),
            pbo=float(wf.pbo),
        )


@router.post("/paper/run", response_model=RunResponse)
def paper_run(req: RunRequest) -> RunResponse:
    with _http_errors():
        receipt = run_once(
            req.as_of,
            req.receipt_hash,
            req.spec,
            broker=SimulatedBroker(),
            refresh=refresh_offline,
        )
        return RunResponse(run_hash=receipt.run_hash, receipt=receipt)


@router.get("/paper/runs", response_model=list[RunResponse])
def paper_runs(
    limit: int = Query(default=50, ge=1, le=500),
) -> list[RunResponse]:
    with _http_errors():
        return [
            RunResponse(run_hash=receipt.run_hash, receipt=receipt)
            for receipt in list_runs(limit)
        ]


class ReadyResponse(BaseModel):
    status: Literal["ok", "degraded"]
    pit_ready: bool
    cockpit_ready: bool
    ledger_ok: bool
    n_bars: int


@router.get("/health", response_model=ReadyResponse)
def health() -> ReadyResponse | JSONResponse:
    n_bars = 0
    if Path(config.PIT_PATH).exists():
        snap = snapshot.cached_freeze(date(2021, 12, 31))
        n_bars = snapshot.row_counts(snap)["bars"]
    pit_ready = n_bars > 0
    cockpit_ready = (config.ROOT / "cockpit" / "index.html").is_file()
    ledger_path = Path(config.LEDGER_PATH)
    ledger_ok = ledger_path.exists() and AuditLedger(ledger_path).verify_chain()
    ready = pit_ready and cockpit_ready and ledger_ok
    body = ReadyResponse(
        status="ok" if ready else "degraded",
        pit_ready=pit_ready,
        cockpit_ready=cockpit_ready,
        ledger_ok=ledger_ok,
        n_bars=int(n_bars),
    )
    if ready:
        return body
    return JSONResponse(status_code=503, content=body.model_dump())
