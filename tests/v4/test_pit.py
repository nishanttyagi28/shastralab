from __future__ import annotations

import shutil
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from arthaquant import config
from arthaquant.pit import artifacts, snapshot, store
from arthaquant.pit import calendar as cal

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "pit"
T_2020_03_11 = datetime(2020, 3, 11, 21, 0, tzinfo=UTC)


def _utc(value: object) -> datetime:
    return pd.Timestamp(value).tz_convert("UTC").to_pydatetime()


def test_snapshot_physically_excludes_future() -> None:
    with snapshot.freeze(T_2020_03_11) as snap:
        dbs = [
            str(r[0])
            for r in snap.con.execute("SELECT database_name FROM duckdb_databases()").fetchall()
        ]
        assert "raw" not in dbs
        for table in ("bars", "actions", "fund", "macro", "macro_vintages", "docs", "artifacts"):
            row = snap.con.execute(f"SELECT MAX(known_at) FROM {table}").fetchone()
            if row is not None and row[0] is not None:
                assert _utc(row[0]) <= T_2020_03_11, table
        bars = snapshot.bars_tr(snap)
        assert _utc(bars["known_at"].max()) <= T_2020_03_11
        aapl_days = set(bars[bars["ticker"] == "AAPL"]["session_date"].astype(str))
        assert "2020-03-11" in aapl_days and "2020-03-12" not in aapl_days
        reliance = set(bars[bars["ticker"] == "RELIANCE.NS"]["session_date"].astype(str))
        assert "2020-03-11" in reliance and "2020-03-12" not in reliance
        crypto = set(bars[bars["ticker"] == "BTC-USD"]["session_date"].astype(str))
        assert "2020-03-10" in crypto and "2020-03-11" not in crypto


def test_snapshot_hash_deterministic_and_future_invariant(tmp_path: Path) -> None:
    copied = tmp_path / "pit.duckdb"
    shutil.copy(Path(config.PIT_PATH), copied)
    with snapshot.freeze(T_2020_03_11, copied) as first, snapshot.freeze(
        T_2020_03_11, copied
    ) as second:
        assert first.hash == second.hash
        before = first.hash
    future = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "session_date": date(2022, 1, 3),
                "event_time": datetime(2022, 1, 3, 21, 0, tzinfo=UTC),
                "known_at": datetime(2022, 1, 3, 21, 15, tzinfo=UTC),
                "open": 180.0,
                "high": 182.0,
                "low": 179.0,
                "close": 181.0,
                "volume": 1e6,
                "open_known_at": datetime(2022, 1, 3, 14, 30, tzinfo=UTC),
                "source": "test",
                "pit_quality": "exact",
            }
        ]
    )
    store.append_rows("pit_bars", future, "test_future", copied)
    with snapshot.freeze(T_2020_03_11, copied) as after:
        assert after.hash == before
    later = datetime(2022, 1, 4, tzinfo=UTC)
    with snapshot.freeze(later, copied) as changed:
        assert changed.hash != before


def test_revision_asof_first_vintage() -> None:
    raw = pd.read_parquet(FIXTURES / "macro_vintages.parquet")
    payems = raw[(raw["series"] == "PAYEMS") & (raw["obs_date"].astype(str) == "2020-02-01")]
    t1 = datetime(2020, 3, 11, 21, 0, tzinfo=UTC)
    t2 = datetime(2020, 4, 15, 21, 0, tzinfo=UTC)
    known1 = payems[pd.to_datetime(payems["known_at"], utc=True) <= pd.Timestamp(t1)]
    known2 = payems[pd.to_datetime(payems["known_at"], utc=True) <= pd.Timestamp(t2)]
    expected1 = float(known1.sort_values("known_at")["value"].iloc[-1])
    expected2 = float(known2.sort_values("known_at")["value"].iloc[-1])
    assert expected1 != expected2
    with snapshot.freeze(t1) as s1:
        m1 = snapshot.macro(s1, "PAYEMS")
        value1 = float(m1[m1["obs_date"] == date(2020, 2, 1)]["value"].iloc[0])
    with snapshot.freeze(t2) as s2:
        m2 = snapshot.macro(s2, "PAYEMS")
        value2 = float(m2[m2["obs_date"] == date(2020, 2, 1)]["value"].iloc[0])
    assert value1 == pytest.approx(expected1)
    assert value2 == pytest.approx(expected2)
    assert value1 != value2
    revisions = snapshot.revision_diff("PAYEMS", date(2020, 2, 1))
    assert len(revisions) >= 2
    assert float(revisions.iloc[0]["value"]) == pytest.approx(expected1)


def _expected_raw_tr(ticker: str, session_day: date, as_of_day: date) -> float:
    bars = pd.read_parquet(FIXTURES / "market_bars.parquet")
    raw = bars[bars["ticker"] == ticker].copy()
    raw["d"] = pd.to_datetime(raw["session_date"]).dt.date
    raw = raw.sort_values("d").reset_index(drop=True)
    price = float(raw.loc[raw["d"] == session_day, "close"].iloc[0])
    acts = pd.read_parquet(FIXTURES / "corp_actions.parquet")
    acts = acts[(acts["ticker"] == ticker) & (acts["kind"] == "dividend")].copy()
    acts["d"] = pd.to_datetime(acts["ex_date"]).dt.date
    acts = acts[(acts["d"] <= as_of_day) & (acts["d"] > session_day)].sort_values("d")
    for act in acts.itertuples(index=False):
        prior = raw[raw["d"] < act.d]
        if prior.empty:
            continue
        prev_close = float(prior["close"].iloc[-1])
        price *= 1.0 - float(act.value) / prev_close
    return price


def test_adj_close_trap() -> None:
    t_pre = datetime(2020, 8, 28, 21, 0, tzinfo=UTC)
    with snapshot.freeze(t_pre) as snap:
        bars = snapshot.bars_tr(snap, ["AAPL"])
    row = bars[bars["session_date"].astype(str) == "2020-08-28"].iloc[0]
    expected = _expected_raw_tr("AAPL", date(2020, 8, 28), date(2020, 8, 28))
    assert float(row["close_tr"]) == pytest.approx(expected, rel=1e-12)
    ref = pd.read_parquet(FIXTURES / "adj_close_reference.parquet")
    ref_row = ref[(ref["ticker"] == "AAPL") & (ref["session_date"].astype(str) == "2020-08-28")]
    adj = float(ref_row["adj_close"].iloc[0])
    assert not pytest.approx(float(row["close_tr"]), rel=1e-6) == adj


@pytest.mark.parametrize(
    ("ticker", "session_day", "event_iso", "known_iso", "open_iso"),
    [
        ("RELIANCE.NS", date(2020, 1, 2), "2020-01-02T10:00:00+00:00",
         "2020-01-02T10:15:00+00:00", "2020-01-02T03:45:00+00:00"),
        ("AAPL", date(2020, 1, 15), "2020-01-15T21:00:00+00:00",
         "2020-01-15T21:15:00+00:00", "2020-01-15T14:30:00+00:00"),
        ("AAPL", date(2020, 7, 15), "2020-07-15T20:00:00+00:00",
         "2020-07-15T20:15:00+00:00", "2020-07-15T13:30:00+00:00"),
        ("BTC-USD", date(2020, 1, 2), "2020-01-02T23:59:59.999+00:00",
         "2020-01-03T00:00:59.999+00:00", "2020-01-02T00:00:00+00:00"),
    ],
    ids=["NSE", "US_winter", "US_summer", "crypto"],
)
def test_session_close_known_at(
    ticker: str, session_day: date, event_iso: str, known_iso: str, open_iso: str
) -> None:
    with snapshot.freeze(datetime(2020, 12, 31, 23, 59, tzinfo=UTC)) as snap:
        row = snap.con.execute(
            "SELECT event_time, known_at, open_known_at FROM bars "
            "WHERE ticker = ? AND session_date = ?",
            [ticker, session_day],
        ).fetchone()
    assert row is not None
    assert pd.Timestamp(row[0]).tz_convert("UTC") == pd.Timestamp(event_iso)
    assert pd.Timestamp(row[1]).tz_convert("UTC") == pd.Timestamp(known_iso)
    assert pd.Timestamp(row[2]).tz_convert("UTC") == pd.Timestamp(open_iso)


def test_after_hours_next_session() -> None:
    facts = pd.read_parquet(FIXTURES / "edgar_facts.parquet")
    row = facts[facts["accession"] == "0000320193-20-000062"].iloc[0]
    accepted = _utc(row["known_at"])
    et = accepted.astimezone(ZoneInfo("America/New_York"))
    assert et.hour >= 16
    next_open = cal.next_session_open("AAPL", accepted)
    assert next_open > accepted
    assert next_open.astimezone(ZoneInfo("America/New_York")).date() == date(2020, 7, 31)
    before = accepted - timedelta(seconds=1)
    with snapshot.freeze(before) as snap:
        assert snapshot.docs(snap, "AAPL") == []
    after = next_open
    with snapshot.freeze(after) as snap:
        chunks = snapshot.docs(snap, "AAPL")
        assert any("0000320193-20-000062" in c.chunk_id for c in chunks)


def test_artifact_after_T_rejected() -> None:
    t = datetime(2020, 6, 1, tzinfo=UTC)
    with snapshot.freeze(t) as snap:
        usable = artifacts.ModelArtifact(
            artifact_id="hmm-1", kind="hmm", trained_through=t - timedelta(days=1),
            params_sha256="a" * 64, path="x", known_at=t,
        )
        artifacts.assert_usable(usable, snap)
        future = artifacts.ModelArtifact(
            artifact_id="hmm-2", kind="hmm", trained_through=t + timedelta(days=1),
            params_sha256="b" * 64, path="y", known_at=t,
        )
        with pytest.raises(ValueError):
            artifacts.assert_usable(future, snap)
        naive = artifacts.ModelArtifact(
            artifact_id="hmm-3", kind="hmm",
            trained_through=datetime(2020, 5, 1), params_sha256="c" * 64,
            path="z", known_at=t,
        )
        with pytest.raises(ValueError):
            artifacts.assert_usable(naive, snap)


def test_fill_next_open() -> None:
    with snapshot.freeze(datetime(2020, 3, 11, 21, 0, tzinfo=UTC)) as snap:
        bars = snapshot.bars_tr(snap, ["AAPL", "RELIANCE.NS"])
    for ticker, group in bars.groupby("ticker"):
        ordered = group.sort_values("session_date")
        opens = [_utc(v) for v in ordered["open_known_at"]]
        known = [_utc(v) for v in ordered["known_at"]]
        for i in range(1, len(ordered)):
            assert opens[i] > known[i - 1], ticker
        assert cal.next_session_open(str(ticker), known[-1]) >= known[-1]
