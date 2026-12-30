"""FRED/ALFRED macro vintages -> pit_macro."""

from __future__ import annotations

import io
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from shastralab import config
from shastralab.pit import store

Fetch = Callable[[str], bytes]
ET = ZoneInfo("America/New_York")
FREDGRAPH_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
ALFRED_URL = (
    "https://alfred.stlouisfed.org/graph/alfredgraph.csv"
    "?id={series}&vintage_date={vintage}"
)


def _ts_utc(value: object) -> datetime:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        raise ValueError(f"naive timestamp in macro fixture: {value!r}")
    return ts.tz_convert("UTC").to_pydatetime()


def parse_fred_csv(payload: bytes) -> pd.DataFrame:
    frame = pd.read_csv(
        io.BytesIO(payload),
        names=["obs_date", "value"],
        header=0,
        parse_dates=[0],
        na_values=["."],
    )
    frame["obs_date"] = frame["obs_date"].dt.date
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    return frame.dropna(subset=["value"])


def _release_time(day: date) -> datetime:
    return datetime.combine(day, time(8, 30), tzinfo=ET).astimezone(UTC)


def build_macro_rows(
    series: str,
    frame: pd.DataFrame,
    known_for: Callable[[date], datetime],
    source: str,
    pit_quality: str,
) -> pd.DataFrame:
    rows = [
        {
            "series": series,
            "obs_date": obs_date,
            "value": float(value),
            "event_time": datetime.combine(obs_date, time(0, 0), tzinfo=UTC),
            "known_at": known_for(obs_date),
            "source": source,
            "pit_quality": pit_quality,
        }
        for obs_date, value in zip(frame["obs_date"], frame["value"], strict=True)
    ]
    return pd.DataFrame(rows)


def ingest_macro_fixtures(
    fixture_dir: Path, pit_path: Path | None = None
) -> dict[str, int]:
    fixture_dir = Path(fixture_dir)
    raw = pd.read_parquet(fixture_dir / "macro_vintages.parquet")
    frame = pd.DataFrame(
        {
            "series": raw["series"].astype(str),
            "obs_date": [pd.Timestamp(v).date() for v in raw["obs_date"]],
            "value": raw["value"].astype(float),
            "event_time": [_ts_utc(v) for v in raw["event_time"]],
            "known_at": [_ts_utc(v) for v in raw["known_at"]],
            "source": raw["source"].astype(str),
            "pit_quality": raw["pit_quality"].astype(str),
        }
    )
    store.append_rows("pit_macro", frame, "fixtures:macro", pit_path)
    return {"pit_macro": len(frame)}


def ingest_fredgraph(
    series: str,
    fetch: Fetch,
    pit_path: Path | None = None,
    lag_days: int | None = None,
) -> dict[str, int]:
    lag = config.PUBLICATION_LAG.get(series, 1) if lag_days is None else lag_days
    frame = parse_fred_csv(fetch(FREDGRAPH_URL.format(series=series)))
    rows = build_macro_rows(
        series,
        frame,
        lambda d: _release_time(d + timedelta(days=lag)),
        f"FRED fredgraph.csv id={series} lag={lag}d",
        "lagged_proxy",
    )
    if not rows.empty:
        store.append_rows("pit_macro", rows, f"online:fred:{series}", pit_path)
    return {"pit_macro": len(rows)}


def ingest_alfred_vintage(
    series: str,
    vintage_date: date,
    fetch: Fetch,
    pit_path: Path | None = None,
) -> dict[str, int]:
    url = ALFRED_URL.format(series=series, vintage=vintage_date.isoformat())
    frame = parse_fred_csv(fetch(url))
    known = _release_time(vintage_date)
    rows = build_macro_rows(
        series,
        frame,
        lambda _: known,
        f"ALFRED alfredgraph.csv vintage_date={vintage_date.isoformat()}",
        "vintage",
    )
    if not rows.empty:
        store.append_rows(
            "pit_macro", rows, f"online:alfred:{series}:{vintage_date}", pit_path
        )
    return {"pit_macro": len(rows)}
