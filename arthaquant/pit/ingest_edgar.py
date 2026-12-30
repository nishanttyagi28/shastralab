"""SEC EDGAR submissions/companyfacts and filing chunks -> pit_fund / pit_docs."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from arthaquant.pit import store

Fetch = Callable[[str], bytes]
ET = ZoneInfo("America/New_York")
SEC_CONCEPTS = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "NetIncomeLoss",
    "NetCashProvidedByUsedInOperatingActivities",
    "AccountsReceivableNetCurrent",
    "Assets",
)


def _ts_utc(value: object) -> datetime:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        raise ValueError(f"naive timestamp in EDGAR fixture: {value!r}")
    return ts.tz_convert("UTC").to_pydatetime()


def _opt_date(value: object) -> date | None:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if pd.isna(value):
        return None
    return pd.Timestamp(value).date()


def _et_close(day: date) -> datetime:
    return datetime.combine(day, time(23, 59), tzinfo=ET).astimezone(UTC)


def ingest_edgar_fixtures(
    fixture_dir: Path, pit_path: Path | None = None
) -> dict[str, int]:
    fixture_dir = Path(fixture_dir)
    facts = pd.read_parquet(fixture_dir / "edgar_facts.parquet")
    fund = pd.DataFrame(
        {
            "ticker": facts["ticker"].astype(str),
            "cik": facts["cik"].astype(str),
            "concept": facts["concept"].astype(str),
            "unit": facts["unit"].astype(str),
            "period_start": [_opt_date(v) for v in facts["period_start"]],
            "period_end": [_opt_date(v) for v in facts["period_end"]],
            "fp": facts["fp"].astype("string").fillna(""),
            "form": facts["form"].astype(str),
            "accession": facts["accession"].astype(str),
            "value": facts["value"].astype(float),
            "event_time": [_ts_utc(v) for v in facts["event_time"]],
            "known_at": [_ts_utc(v) for v in facts["known_at"]],
            "pit_quality": "exact",
        }
    )
    chunks = pd.read_parquet(fixture_dir / "filing_chunks.parquet")
    docs = pd.DataFrame(
        {
            "chunk_id": chunks["chunk_id"].astype(str),
            "ticker": chunks["ticker"].astype(str),
            "accession": chunks["accession"].astype(str),
            "section": chunks["section"].astype(str),
            "url": chunks["url"].astype(str),
            "text": chunks["text"].astype(str),
            "text_sha256": chunks["text_sha256"].astype(str),
            "event_time": [_ts_utc(v) for v in chunks["event_time"]],
            "known_at": [_ts_utc(v) for v in chunks["known_at"]],
            "pit_quality": chunks["pit_quality"].astype(str),
        }
    )
    store.append_rows("pit_fund", fund, "fixtures:edgar_facts", pit_path)
    store.append_rows("pit_docs", docs, "fixtures:filings", pit_path)
    return {"pit_fund": len(fund), "pit_docs": len(docs)}


def _facts_rows(
    ticker: str,
    cik: str,
    payload: bytes,
    acceptances: dict[str, dict[str, str]],
) -> list[dict[str, object]]:
    gaap = json.loads(payload.decode("utf-8"))["facts"]["us-gaap"]
    rows: list[dict[str, object]] = []
    for concept in SEC_CONCEPTS:
        for unit, items in gaap.get(concept, {}).get("units", {}).items():
            for item in items:
                acc = str(item.get("accn", ""))
                meta = acceptances.get(acc)
                if meta is None or not meta.get("acceptance"):
                    continue
                end = pd.Timestamp(item["end"]).date()
                start = item.get("start")
                known = _ts_utc(meta["acceptance"])
                rows.append(
                    {
                        "ticker": ticker,
                        "cik": cik,
                        "concept": concept,
                        "unit": str(unit),
                        "period_start": pd.Timestamp(start).date() if start else None,
                        "period_end": end,
                        "fp": str(item.get("fp") or ""),
                        "form": meta["form"],
                        "accession": acc,
                        "value": float(item["val"]),
                        "event_time": _et_close(end),
                        "known_at": known,
                        "pit_quality": "exact",
                    }
                )
    keys = ["cik", "concept", "unit", "period_end", "accession"]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return []
    frame = frame.drop_duplicates(keys, keep="last")
    return frame.to_dict(orient="records")


def ingest_edgar_online(
    ticker: str, cik: str, fetch: Fetch, pit_path: Path | None = None
) -> dict[str, int]:
    base = f"https://data.sec.gov/submissions/CIK{cik}.json"
    sub = json.loads(fetch(base).decode("utf-8"))
    blocks: list[dict[str, Any]] = [sub["filings"]["recent"]]
    for extra in sub["filings"].get("files", []):
        url = f"https://data.sec.gov/submissions/{extra['name']}"
        blocks.append(json.loads(fetch(url).decode("utf-8")))
    acceptances: dict[str, dict[str, str]] = {}
    for blk in blocks:
        for i, acc in enumerate(blk.get("accessionNumber", [])):
            acceptances[str(acc)] = {
                "form": str(blk["form"][i]),
                "acceptance": str(blk["acceptanceDateTime"][i]),
                "report_date": str(blk["reportDate"][i]),
            }
    facts_url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    rows = _facts_rows(ticker, cik, fetch(facts_url), acceptances)
    if not rows:
        return {"pit_fund": 0}
    store.append_rows("pit_fund", pd.DataFrame(rows), f"online:edgar:{ticker}", pit_path)
    return {"pit_fund": len(rows)}


def known_at_from_acceptance(acceptance: str) -> datetime:
    ts = pd.Timestamp(acceptance)
    if ts.tzinfo is None:
        ts = ts.tz_localize(UTC)
    return ts.tz_convert(UTC).to_pydatetime()
