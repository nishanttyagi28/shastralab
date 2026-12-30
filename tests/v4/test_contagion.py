from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shastralab.contagion import align, spillover
from shastralab.pit import snapshot

AS_OF = datetime(2022, 1, 2, tzinfo=UTC)


@pytest.fixture(scope="module")
def snap(pit_store: Path) -> snapshot.Snapshot:
    with snapshot.freeze(AS_OF) as snap_obj:
        yield snap_obj


def test_gfevd_rows_sum_to_one() -> None:
    rng = np.random.default_rng(0)
    coefs = rng.normal(0.0, 0.1, size=(2, 3, 3))
    a = rng.normal(size=(3, 3))
    sigma = a @ a.T / 3.0 + 0.1 * np.eye(3)
    theta = spillover.gfevd(coefs, sigma, horizon=10)
    assert theta.shape == (3, 3)
    assert np.all(theta >= 0.0)
    assert np.allclose(theta.sum(axis=1), 1.0)
    theta_one = spillover.gfevd(coefs, sigma, horizon=1)
    assert np.allclose(theta_one.sum(axis=1), 1.0)


def test_dy_low_for_independent_high_for_duplicated() -> None:
    rng = np.random.default_rng(42)
    n = 2500
    base = rng.normal(0.0, 1.0, n)
    other = rng.normal(0.0, 1.0, n)
    independent = pd.DataFrame({"a": base, "b": other})
    duplicated = pd.DataFrame({"a": base, "b": base})
    theta_ind = spillover.dy_from_returns(independent, lags=2, horizon=10)
    theta_dup = spillover.dy_from_returns(duplicated, lags=2, horizon=10)
    total_ind = spillover.total_spillover(theta_ind)
    total_dup = spillover.total_spillover(theta_dup)
    assert np.allclose(theta_dup.sum(axis=1), 1.0)
    assert total_ind < 5.0
    assert total_dup > 40.0
    assert total_dup > total_ind
    to, frm, net = spillover.directional_spillover(theta_dup, ["a", "b"])
    assert sum(to.values()) == pytest.approx(sum(frm.values()))
    assert net["a"] == pytest.approx(frm["a"] - to["a"])


def test_us_return_used_next_nse_session(snap: snapshot.Snapshot) -> None:
    bars = snapshot.bars_tr(snap, ["AAPL", "RELIANCE.NS"])
    aapl = bars[bars["ticker"] == "AAPL"].sort_values("session_date").reset_index(drop=True)
    aapl_rets = aapl["close_tr"].astype(float).pct_change()
    aapl_days = pd.to_datetime(aapl["session_date"]).dt.date
    ret_by_day = {
        day: float(value) for day, value in zip(aapl_days, aapl_rets, strict=False)
    }
    nse = bars[bars["ticker"] == "RELIANCE.NS"].copy()
    nse["day"] = pd.to_datetime(nse["session_date"]).dt.date
    nse["ts"] = pd.to_datetime(nse["known_at"], utc=True)
    clock = align.info_clock_returns(snap, ["AAPL", "RELIANCE.NS"])
    assert clock.index.name == "close_utc"
    ts_jan6 = nse.loc[nse["day"] == date(2020, 1, 6), "ts"].iloc[0]
    ts_jan7 = nse.loc[nse["day"] == date(2020, 1, 7), "ts"].iloc[0]
    us_jan3 = ret_by_day[date(2020, 1, 3)]
    us_jan6 = ret_by_day[date(2020, 1, 6)]
    assert clock.loc[ts_jan6, "AAPL"] == pytest.approx(us_jan3, rel=1e-12)
    assert clock.loc[ts_jan6, "AAPL"] != pytest.approx(us_jan6, rel=1e-6)
    assert clock.loc[ts_jan7, "AAPL"] == pytest.approx(us_jan6, rel=1e-12)
