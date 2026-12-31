"""ShastraLab v5 API: regime-switching factor-neutral optimizer."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from shastralab.api.v4_common import DEFAULT_AS_OF
from shastralab.api.v4_common import utc as _utc
from shastralab.governance.ledger import PolicyViolation
from shastralab.pit import snapshot
from shastralab.quant.portfolio import NeutralResult
from shastralab.strategy import StrategySpec, market_panel, optimize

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
