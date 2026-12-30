"""ArthaQuant v4 API: PIT snapshot, revisions, leakage audit, cockpit WebSocket."""

from __future__ import annotations

import asyncio
from datetime import date, datetime
from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from arthaquant.pit import calendar as cal
from arthaquant.pit import leakage, snapshot

router = APIRouter(prefix="/api/v4")
ws_router = APIRouter()
PANEL_TICKERS = [
    "AAPL", "MSFT", "RELIANCE.NS", "^NSEI", "^GSPC", "BTC-USD", "SPY", "GLD", "TLT",
]
DISPLAY_END = "2021-12-31"


class AuditRequest(BaseModel):
    builtin: str | None = None
    dsl_text: str | None = None
    as_of_end: datetime
    n_probes: int = Field(default=24, ge=1, le=100)
    seed: int = 42


def _utc(value: datetime) -> datetime:
    try:
        return cal.require_utc(value)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _parse_iso(value: str) -> datetime:
    return cal.require_utc(datetime.fromisoformat(value.strip().replace("Z", "+00:00")))


def _iso_ts(value: object) -> tuple[datetime, str]:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        raise ValueError("naive timestamp in store")
    aware = cal.require_utc(ts.to_pydatetime())
    return aware, aware.isoformat()


def _panel_bars(snap: snapshot.Snapshot) -> list[dict[str, Any]]:
    frame = snapshot.bars_tr(snap, PANEL_TICKERS)
    out: list[dict[str, Any]] = []
    for ticker, group in frame.groupby("ticker", sort=True):
        points = [
            [row.session_date.isoformat(), float(row.close_tr)]
            for row in group.itertuples(index=False)
            if pd.notna(row.close_tr)
        ]
        out.append({"ticker": str(ticker), "points": points})
    return out


def _panel_macro(snap: snapshot.Snapshot) -> dict[str, Any]:
    frame = snapshot.macro(snap, "PAYEMS")
    points = [
        [row.obs_date.isoformat(), float(row.value)]
        for row in frame.itertuples(index=False)
        if row.value is not None and pd.notna(row.value)
    ]
    result: dict[str, Any] = {"series": "PAYEMS", "points": points, "revisions": None}
    if not frame.empty:
        obs_date = frame["obs_date"].iloc[-1]
        history = snapshot.revision_diff("PAYEMS", obs_date)
        vintages = []
        for row in history.itertuples(index=False):
            _, known_iso = _iso_ts(row.known_at)
            vintages.append({"known_at": known_iso, "value": float(row.value)})
        result["revisions"] = {"obs_date": obs_date.isoformat(), "vintages": vintages}
    return result


def _panel_payload(snap: snapshot.Snapshot) -> dict[str, Any]:
    return {
        "as_of": snap.as_of.isoformat(),
        "axis_end": DISPLAY_END,
        "bars": _panel_bars(snap),
        "macro": _panel_macro(snap),
    }


def _audit_data(
    builtin: str, when: datetime, n_probes: int, seed: int
) -> tuple[dict[str, Any], str]:
    if builtin not in leakage.BUILTIN_SIGNALS:
        raise HTTPException(status_code=404, detail=f"unknown builtin signal: {builtin}")
    signal = leakage.BUILTIN_SIGNALS[builtin]
    cert = leakage.audit(signal, leakage.signal_sha256(signal), when, n_probes=n_probes, seed=seed)
    cert_hash = leakage.persist_certificate(cert)
    data = cert.model_dump(mode="json")
    data["cert_hash"] = cert_hash
    return data, cert.snapshot_hash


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
        known, known_iso = _iso_ts(row.known_at)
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
    if req.builtin is None:
        if req.dsl_text:
            raise HTTPException(status_code=501, detail="dsl_text signals arrive in Wave 2")
        raise HTTPException(status_code=422, detail="provide builtin or dsl_text")
    data, _ = _audit_data(req.builtin, when, req.n_probes, req.seed)
    return data


async def _ws_scrub(ws: WebSocket, msg: dict[str, Any]) -> None:
    await asyncio.sleep(0.15)
    try:
        when = _parse_iso(str(msg.get("as_of")))
    except ValueError as exc:
        await ws.send_json({"type": "error", "detail": str(exc)})
        return
    with snapshot.freeze(when) as snap:
        snap_msg = {
            "type": "snapshot",
            "as_of": snap.as_of.isoformat(),
            "snapshot_hash": snap.hash,
            "row_counts": snapshot.row_counts(snap),
            "quality_mix": snap.quality_mix,
        }
        panel_msg = {
            "type": "panel",
            "panel": "timetravel",
            "as_of": snap.as_of.isoformat(),
            "snapshot_hash": snap.hash,
            "data": _panel_payload(snap),
        }
    await ws.send_json(snap_msg)
    await ws.send_json(panel_msg)


async def _ws_run_audit(ws: WebSocket, msg: dict[str, Any]) -> None:
    builtin = str(msg.get("builtin", "momentum_20"))
    try:
        when = _parse_iso(str(msg.get("as_of_end") or msg.get("as_of")))
        data, snap_hash = _audit_data(
            builtin, when, int(msg.get("n_probes", 24)), int(msg.get("seed", 42))
        )
    except (ValueError, HTTPException) as exc:
        detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
        await ws.send_json({"type": "error", "detail": detail})
        return
    await ws.send_json(
        {
            "type": "panel",
            "panel": "leakage",
            "as_of": when.isoformat(),
            "snapshot_hash": snap_hash,
            "data": data,
        }
    )


@ws_router.websocket("/ws/cockpit")
async def cockpit_ws(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            msg = await ws.receive_json()
            kind = str(msg.get("type", ""))
            if kind == "scrub":
                await _ws_scrub(ws, msg)
            elif kind == "run_audit":
                await _ws_run_audit(ws, msg)
            else:
                await ws.send_json({"type": "error", "detail": f"unknown message type: {kind}"})
    except WebSocketDisconnect:
        return
