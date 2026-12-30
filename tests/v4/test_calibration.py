from __future__ import annotations

import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from arthaquant.ic import (
    backfill_weekly,
    brier_score,
    brier_skill_score,
    calibration_report,
    hedge_weights,
    init_v4_ic,
    murphy_decomposition,
    narrate,
    narrate_report,
    run_debate,
)
from arthaquant.pit import snapshot

T_EARLY = datetime(2020, 3, 11, 21, 0, tzinfo=UTC)


def _insert_pred(
    conn: sqlite3.Connection, pred_id: str, agent: str, resolves: str,
    outcome: int | None, log_loss: float | None, brier: float | None,
    prob: float = 0.6,
) -> None:
    conn.execute(
        "INSERT INTO ic_predictions (pred_id, debate_id, as_of, ticker, agent, "
        "horizon_days, prob_up, resolves_known_at, outcome, log_loss, brier) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (pred_id, "d1", "2020-01-01T00:00:00+00:00", "BTC-USD", agent, 20,
         prob, resolves, outcome, log_loss, brier),
    )


def test_murphy_decomposition_identity() -> None:
    centers = [0.05 + 0.1 * i for i in range(10)]
    probs = centers * 3
    outcomes = [0, 0, 1, 0, 1, 1, 0, 1, 1, 1] * 3
    decomp = murphy_decomposition(probs, outcomes, n_bins=10)
    assert decomp.brier == pytest.approx(brier_score(probs, outcomes), abs=1e-12)
    assert decomp.brier == pytest.approx(
        decomp.reliability - decomp.resolution + decomp.uncertainty, abs=1e-12
    )
    assert decomp.rel == decomp.reliability
    assert decomp.res == decomp.resolution
    assert decomp.unc == decomp.uncertainty


def test_brier_skill_score_vs_climatology() -> None:
    outcomes = [1, 0, 1, 0, 1, 0, 1, 0]
    good = [0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1]
    base = [0.5] * 8
    bad = [0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9]
    assert brier_skill_score(good, outcomes, base) > 0.5
    assert brier_skill_score(base, outcomes, base) == pytest.approx(0.0)
    assert brier_skill_score(bad, outcomes, base) < 0.0
    assert brier_skill_score(good, outcomes, 0.5) > 0.5


def test_weights_ignore_unresolved(tmp_path: Path) -> None:
    v4 = tmp_path / "v4.sqlite"
    init_v4_ic(v4)
    conn = sqlite3.connect(v4)
    try:
        _insert_pred(conn, "a1", "A", "2020-01-10T00:00:00+00:00", 1, 0.2, 0.1)
        _insert_pred(conn, "b1", "B", "2020-01-10T00:00:00+00:00", 0, 0.8, 0.4)
        conn.commit()
        before = hedge_weights(
            datetime(2020, 2, 1, tzinfo=UTC), ["A", "B"], v4_path=v4
        )
        _insert_pred(conn, "a2", "A", "2020-12-01T00:00:00+00:00", None, None, None)
        _insert_pred(conn, "b2", "B", "2021-01-01T00:00:00+00:00", 1, 0.0, 0.0)
        conn.commit()
        after = hedge_weights(
            datetime(2020, 2, 1, tzinfo=UTC), ["A", "B"], v4_path=v4
        )
    finally:
        conn.close()
    assert before == pytest.approx(after)
    assert sum(after.values()) == pytest.approx(1.0)
    assert after["A"] > after["B"]


def test_narrator_number_dropped(pit_store: Path, tmp_path: Path) -> None:
    v4 = tmp_path / "narrator.sqlite"
    with snapshot.freeze(T_EARLY) as snap:
        result = run_debate(snap, "BTC-USD", 20, persist=False, v4_path=v4)
    fake = lambda _: (  # noqa: E731
        "The committee is 98765.4321 percent confident. "
        "The verified evidence supports the committee view."
    )
    text = narrate(result, fake)
    assert "98765.4321" not in text
    report = narrate_report(result, fake)
    assert any("98765.4321" in sentence for sentence in report["dropped"])
    assert report["kept"]


def test_backfill_weekly_and_calibration_report(tmp_path: Path) -> None:
    v4 = tmp_path / "backfill.sqlite"
    count = backfill_weekly(
        date(2020, 1, 1), date(2020, 2, 7), ["BTC-USD"], 20, v4_path=v4
    )
    assert count == 6
    conn = sqlite3.connect(v4)
    try:
        debates = conn.execute("SELECT COUNT(*) FROM ic_debates").fetchone()[0]
        claims = conn.execute("SELECT COUNT(*) FROM ic_claims").fetchone()[0]
        preds = conn.execute("SELECT COUNT(*) FROM ic_predictions").fetchone()[0]
        resolved = conn.execute(
            "SELECT COUNT(*) FROM ic_predictions WHERE outcome IS NOT NULL"
        ).fetchone()[0]
    finally:
        conn.close()
    assert debates == 6
    assert claims > 0
    assert preds == 24
    assert resolved == 24
    report = calibration_report(v4_path=v4)
    assert report["n"] == 24
    assert set(report["agents"]) == {
        "Bull", "ForensicShortSeller", "RegimeTail", "Skeptic"
    }
    assert len(report["leaderboard"]) == 4
    for metrics in report["agents"].values():
        assert "reliability_bins" in metrics
        assert "ece" in metrics and "bss_vs_skeptic" in metrics
