"""Shared helpers for the v4 API routers: time parsing, panels and audit payloads."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pandas as pd
from fastapi import HTTPException

from arthaquant.pit import calendar as cal
from arthaquant.pit import leakage, snapshot

PANEL_TICKERS = [
    "AAPL", "MSFT", "RELIANCE.NS", "^NSEI", "^GSPC", "BTC-USD", "SPY", "GLD", "TLT",
]
DEFAULT_AS_OF = datetime(2021, 12, 31, 23, 59, 59, tzinfo=UTC)
DISPLAY_END = "2021-12-31"
DEFAULT_BOOK = ("AAPL", "MSFT", "RELIANCE.NS", "SPY", "BTC-USD")


def utc(value: datetime) -> datetime:
    try:
        return cal.require_utc(value)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def parse_iso(value: str) -> datetime:
    return cal.require_utc(datetime.fromisoformat(value.strip().replace("Z", "+00:00")))


def iso_ts(value: object) -> tuple[datetime, str]:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        raise ValueError("naive timestamp in store")
    aware = cal.require_utc(ts.to_pydatetime())
    return aware, aware.isoformat()


def panel_bars(snap: snapshot.Snapshot) -> list[dict[str, Any]]:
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


def panel_macro(snap: snapshot.Snapshot) -> dict[str, Any]:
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
            _, known_iso = iso_ts(row.known_at)
            vintages.append({"known_at": known_iso, "value": float(row.value)})
        result["revisions"] = {"obs_date": obs_date.isoformat(), "vintages": vintages}
    return result


def panel_payload(snap: snapshot.Snapshot) -> dict[str, Any]:
    return {
        "as_of": snap.as_of.isoformat(),
        "axis_end": DISPLAY_END,
        "bars": panel_bars(snap),
        "macro": panel_macro(snap),
    }


def _dsl_audit_data(
    dsl_text: str, when: datetime, n_probes: int, seed: int
) -> tuple[dict[str, Any], str]:
    from arthaquant.dsl import make_signal_fn, parse
    from arthaquant.hashing import sha256_json

    strategy = parse(dsl_text)
    ast_sha = sha256_json(strategy.model_dump(mode="json"))
    with snapshot.freeze(when) as snap:
        signal = make_signal_fn(strategy, snap)
        cert = leakage.audit(signal, ast_sha, when, n_probes=n_probes, seed=seed)
    cert_hash = leakage.persist_certificate(cert)
    data = cert.model_dump(mode="json")
    data["cert_hash"] = cert_hash
    return data, cert.snapshot_hash


def audit_data(
    builtin: str | None, dsl_text: str | None, when: datetime, n_probes: int, seed: int
) -> tuple[dict[str, Any], str]:
    if builtin is None:
        if not dsl_text:
            raise HTTPException(status_code=422, detail="provide builtin or dsl_text")
        try:
            return _dsl_audit_data(dsl_text, when, n_probes, seed)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if builtin not in leakage.BUILTIN_SIGNALS:
        raise HTTPException(status_code=404, detail=f"unknown builtin signal: {builtin}")
    signal = leakage.BUILTIN_SIGNALS[builtin]
    cert = leakage.audit(signal, leakage.signal_sha256(signal), when,
                         n_probes=n_probes, seed=seed)
    cert_hash = leakage.persist_certificate(cert)
    data = cert.model_dump(mode="json")
    data["cert_hash"] = cert_hash
    return data, cert.snapshot_hash
