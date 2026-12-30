"""Cockpit WebSocket: scrubbing and live panel commands for all six v4 pillars."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from arthaquant.api.v4_common import (
    DEFAULT_AS_OF,
    audit_data,
    panel_payload,
    parse_iso,
    utc,
)
from arthaquant.api.v4_dsl import JailRequest, jail_payload
from arthaquant.api.v4_game import (
    WargameRequest,
    contagion_for,
    killer_for,
    wargame_payload,
)
from arthaquant.api.v4_ic import DebateRequest, debate_payload
from arthaquant.api.v4_paper import paper_payload
from arthaquant.governance.ledger import PolicyViolation
from arthaquant.pit import snapshot

router = APIRouter()
DEFAULT_CONTAGION = ("^NSEI", "^GSPC", "BTC-USD")


def _msg_time(msg: dict[str, Any]) -> datetime:
    raw = msg.get("as_of") or msg.get("as_of_end")
    if raw is None:
        return DEFAULT_AS_OF
    try:
        return parse_iso(str(raw))
    except ValueError:
        return utc(datetime.fromisoformat(str(raw)))


def _send_panel(
    panel: str, as_of: str, snap_hash: str, data: dict[str, Any]
) -> dict[str, Any]:
    return {
        "type": "panel", "panel": panel, "as_of": as_of,
        "snapshot_hash": snap_hash, "data": data,
    }


async def _ws_scrub(ws: WebSocket, msg: dict[str, Any]) -> None:
    await asyncio.sleep(0.15)
    try:
        when = parse_iso(str(msg.get("as_of")))
    except ValueError as exc:
        await ws.send_json({"type": "error", "detail": str(exc)})
        return
    with snapshot.freeze(when) as snap:
        snap_msg = {
            "type": "snapshot", "as_of": snap.as_of.isoformat(),
            "snapshot_hash": snap.hash, "row_counts": snapshot.row_counts(snap),
            "quality_mix": snap.quality_mix,
        }
        panel_msg = _send_panel(
            "timetravel", snap.as_of.isoformat(), snap.hash, panel_payload(snap)
        )
    await ws.send_json(snap_msg)
    await ws.send_json(panel_msg)


async def _ws_audit(ws: WebSocket, msg: dict[str, Any]) -> None:
    builtin = msg.get("builtin", "momentum_20")
    builtin_name = str(builtin) if builtin is not None else None
    dsl_text = msg.get("dsl_text")
    try:
        when = _msg_time(msg)
        data, snap_hash = audit_data(
            builtin_name, None if dsl_text is None else str(dsl_text), when,
            int(msg.get("n_probes", 24)), int(msg.get("seed", 42)),
        )
    except (ValueError, HTTPException) as exc:
        detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
        await ws.send_json({"type": "error", "detail": detail})
        return
    await ws.send_json(_send_panel("leakage", when.isoformat(), snap_hash, data))


def _panel_for(kind: str, msg: dict[str, Any]) -> dict[str, Any] | None:
    if kind == "run_jail":
        text = str(msg.get("text") or msg.get("dsl_text") or "")
        req_jail = JailRequest(
            text=text, family=str(msg.get("family", "cli")),
            as_of=_msg_time(msg), n_probes=int(msg.get("n_probes", 2)),
            n_boot=int(msg.get("n_boot", 100)),
        )
        data = jail_payload(req_jail)
        return _send_panel(
            "jail", req_jail.as_of.isoformat() if req_jail.as_of else data["created_at"],
            str(data["snapshot_hash"]), data,
        )
    if kind == "run_killer":
        when = _msg_time(msg)
        weights = msg.get("weights") or {}
        with snapshot.freeze(when) as snap:
            data = killer_for(snap, weights, float(msg.get("loss", 0.15)))
        return _send_panel("wargame", data["as_of"], data["snapshot_hash"], data)
    if kind == "run_wargame":
        req_wg = WargameRequest.model_validate(msg)
        data = wargame_payload(req_wg)
        return _send_panel("wargame", data["as_of"], data["snapshot_hash"], data)
    if kind == "run_contagion":
        when = _msg_time(msg)
        raw = msg.get("tickers") or list(DEFAULT_CONTAGION)
        names = tuple(raw) if isinstance(raw, list) else tuple(
            t.strip() for t in str(raw).split(",") if t.strip()
        )
        window = int(msg.get("window", 60))
        with snapshot.freeze(when) as snap:
            data = contagion_for(snap, names, window)
        return _send_panel("contagion", data["as_of"], data["snapshot_hash"], data)
    if kind == "run_ic":
        req_ic = DebateRequest.model_validate(msg)
        data = debate_payload(req_ic)
        return _send_panel("ic", str(data["as_of"]), str(data["snapshot_hash"]), data)
    if kind == "run_paper":
        when = _msg_time(msg)
        with snapshot.freeze(when) as snap:
            snap_hash = snap.hash
        data = paper_payload()
        return _send_panel("receipts", when.isoformat(), snap_hash, data)
    return None


async def _ws_command(ws: WebSocket, kind: str, msg: dict[str, Any]) -> None:
    try:
        reply = _panel_for(kind, msg)
    except HTTPException as exc:
        await ws.send_json({"type": "error", "detail": exc.detail})
        return
    except (ValueError, PolicyViolation, KeyError) as exc:
        await ws.send_json({"type": "error", "detail": str(exc)})
        return
    if reply is None:
        await ws.send_json({"type": "error", "detail": f"unknown message type: {kind}"})
        return
    await ws.send_json(reply)


@router.websocket("/ws/cockpit")
async def cockpit_ws(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            msg = await ws.receive_json()
            kind = str(msg.get("type", ""))
            if kind == "scrub":
                await _ws_scrub(ws, msg)
            elif kind == "run_audit":
                await _ws_audit(ws, msg)
            else:
                await _ws_command(ws, kind, msg)
    except WebSocketDisconnect:
        return
