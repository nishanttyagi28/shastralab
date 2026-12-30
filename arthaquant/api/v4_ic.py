"""v4 Calibrated IC debate, calibration and backfill REST endpoints."""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from arthaquant.api.v4_common import DEFAULT_AS_OF, utc
from arthaquant.ic import (
    DEFAULT_TICKERS,
    backfill_weekly,
    calibration_report,
    run_debate,
)
from arthaquant.pit import snapshot

router = APIRouter()


class DebateRequest(BaseModel):
    ticker: str
    as_of: datetime | None = None
    horizon_days: int = 20
    persist: bool = True


class BackfillRequest(BaseModel):
    start: date | None = None
    end: date | None = None
    tickers: list[str] | None = None
    horizon_days: int = 20


def debate_payload(req: DebateRequest) -> dict[str, Any]:
    when = utc(req.as_of if req.as_of is not None else DEFAULT_AS_OF)
    with snapshot.freeze(when) as snap:
        result = run_debate(
            snap, req.ticker, req.horizon_days, persist=req.persist
        )
        payload = result.model_dump(mode="json")
        payload["calibration"] = calibration_report(as_of=snap.as_of)
    return payload


@router.post("/ic/debate")
def ic_debate(req: DebateRequest) -> dict[str, Any]:
    try:
        return debate_payload(req)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/ic/calibration")
def ic_calibration(
    as_of: Annotated[datetime | None, Query()] = None,
) -> dict[str, Any]:
    try:
        when = utc(as_of) if as_of is not None else None
        return calibration_report(as_of=when)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/ic/backfill")
def ic_backfill(req: BackfillRequest) -> dict[str, Any]:
    tickers = req.tickers if req.tickers else list(DEFAULT_TICKERS)
    try:
        count = backfill_weekly(
            req.start, req.end, tickers, int(req.horizon_days)
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "n_debates": int(count),
        "tickers": tickers,
        "start": req.start.isoformat() if req.start else None,
        "end": req.end.isoformat() if req.end else None,
        "horizon_days": int(req.horizon_days),
    }
