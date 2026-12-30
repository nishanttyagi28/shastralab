"""ShastraLab v4 API: PIT snapshot/revisions, leakage audit and router wiring."""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from shastralab.api import v4_dsl, v4_game, v4_ic, v4_paper, v4_ws
from shastralab.api.v4_common import (
    DISPLAY_END,
    PANEL_TICKERS,
    audit_data,
    iso_ts,
)
from shastralab.api.v4_common import utc as _utc
from shastralab.pit import snapshot

router = APIRouter(prefix="/api/v4")
ws_router = APIRouter()


class AuditRequest(BaseModel):
    builtin: str | None = None
    dsl_text: str | None = None
    as_of_end: datetime
    n_probes: int = Field(default=24, ge=1, le=100)
    seed: int = 42


@router.get("/pit/snapshot")
def pit_snapshot(as_of: Annotated[datetime, Query()]) -> dict[str, Any]:
    with snapshot.freeze(_utc(as_of)) as snap:
        return {
            "as_of": snap.as_of.isoformat(),
            "snapshot_hash": snap.hash,
            "row_counts": snapshot.row_counts(snap),
            "quality_mix": snap.quality_mix,
        }


@router.get("/pit/revisions")
def pit_revisions(
    series: str, obs_date: date, as_of: Annotated[datetime | None, Query()] = None
) -> dict[str, Any]:
    when = _utc(as_of) if as_of is not None else None
    frame = snapshot.revision_diff(series, obs_date)
    vintages = []
    for row in frame.itertuples(index=False):
        known, known_iso = iso_ts(row.known_at)
        vintages.append(
            {
                "known_at": known_iso,
                "value": float(row.value),
                "pit_quality": str(row.pit_quality),
                "source": str(row.source),
                "known_by_as_of": (known <= when) if when is not None else None,
            }
        )
    return {
        "series": series,
        "obs_date": obs_date.isoformat(),
        "as_of": when.isoformat() if when is not None else None,
        "vintages": vintages,
    }


@router.post("/leakage/audit")
def leakage_audit(req: AuditRequest) -> dict[str, Any]:
    when = _utc(req.as_of_end)
    data, _ = audit_data(req.builtin, req.dsl_text, when, req.n_probes, req.seed)
    return data


router.include_router(v4_dsl.router)
router.include_router(v4_game.router)
router.include_router(v4_ic.router)
router.include_router(v4_paper.router)
ws_router.include_router(v4_ws.router)

__all__ = ["DISPLAY_END", "PANEL_TICKERS", "router", "ws_router"]
