from __future__ import annotations

import math
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arthaquant.contagion import align, spillover
from arthaquant.pit import snapshot
from arthaquant.wargame import (
    hedge,
    linalg,
    liquidity,
    montecarlo,
    reverse,
    run_scenarios,
    scenarios,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "pit"
AS_OF = datetime(2022, 1, 2, tzinfo=UTC)


@pytest.fixture(scope="module")
def snap(pit_store: Path) -> snapshot.Snapshot:
    with snapshot.freeze(AS_OF) as snap_obj:
        yield snap_obj


@pytest.fixture(scope="module")
def book() -> pd.Series:
    return pd.Series({"AAPL": 0.4, "MSFT": 0.3, "BTC-USD": 0.3})


@pytest.fixture(scope="module")
def library(snap: snapshot.Snapshot, book: pd.Series) -> dict[str, scenarios.Scenario]:
    calibrated = scenarios.library(snap, list(book.index))
    return {scenario.name: scenario for scenario in calibrated}


def test_blend_corr_psd_for_all_lambda() -> None:
    rng = np.random.default_rng(7)
    a = rng.normal(size=(5, 5))
    cov = a @ a.T
    vols = np.sqrt(np.diag(cov))
    corr = cov / np.outer(vols, vols)
    for lam in np.linspace(0.0, 1.0, 11):
        out = linalg.blend_corr(corr, 0.9, float(lam))
        assert out.shape == corr.shape
        assert np.allclose(out, out.T)
        assert np.allclose(np.diag(out), 1.0)
        assert np.linalg.eigvalsh(out).min() >= -1e-9


def test_nearest_psd_repairs_indefinite() -> None:
    a = np.array([[1.0, 2.0], [2.0, 1.0]])
    assert np.linalg.eigvalsh(a).min() < 0.0
    fixed = linalg.nearest_psd(a)
    assert np.allclose(fixed, fixed.T)
    assert np.linalg.eigvalsh(fixed).min() >= -1e-9
    assert np.allclose(linalg.nearest_psd(fixed), fixed, atol=1e-8)
    factor = linalg.safe_cholesky(a)
    assert np.linalg.eigvalsh(factor @ factor.T).min() >= -1e-9


def test_mc_reproducible_and_scenario_order_independent(
    snap: snapshot.Snapshot, book: pd.Series, library: dict[str, scenarios.Scenario]
) -> None:
    first_scenario = library["covid_2020"]
    second_scenario = library["corr_snap_0_9"]
    kwargs = {"horizon": 6, "n_paths": 200, "aum": 1e7, "seed": 11}
    forward = run_scenarios(snap, book, [first_scenario, second_scenario], **kwargs)
    again = run_scenarios(snap, book, [first_scenario, second_scenario], **kwargs)
    reversed_order = run_scenarios(snap, book, [second_scenario, first_scenario], **kwargs)
    for name in (first_scenario.name, second_scenario.name):
        assert forward[name].model_dump() == again[name].model_dump()
        assert forward[name].model_dump() == reversed_order[name].model_dump()


def test_nav_positive_log_returns(snap: snapshot.Snapshot, book: pd.Series) -> None:
    extreme = scenarios.Scenario(
        name="extreme_nav", vol_mult=30.0, force_regime=2,
        jumps=(("BTC-USD", 1, -0.95), ("AAPL", 2, -0.9)),
    )
    nav = montecarlo.nav_paths(
        snap, book, extreme, horizon=20, n_paths=100, aum=1e7, seed=3
    )
    assert nav.shape == (100, 21)
    assert np.all(nav[:, 0] == pytest.approx(1.0))
    assert np.all(np.isfinite(nav))
    assert float(nav.min()) > 0.0


def test_survival_ci_shrinks_with_paths(snap: snapshot.Snapshot, book: pd.Series) -> None:
    scenario = scenarios.Scenario(name="ci_test", vol_mult=2.5, force_regime=2)
    small = montecarlo.simulate(
        snap, book, scenario, horizon=10, n_paths=200, aum=1e7, seed=5
    )
    large = montecarlo.simulate(
        snap, book, scenario, horizon=10, n_paths=2000, aum=1e7, seed=5
    )
    width_small = small.survival_ci[1] - small.survival_ci[0]
    width_large = large.survival_ci[1] - large.survival_ci[0]
    assert width_large < width_small


def test_aum_sweep_survival_monotone(snap: snapshot.Snapshot, book: pd.Series) -> None:
    from arthaquant.wargame import aum_sweep

    scenario = scenarios.Scenario(name="aum_capacity", vol_mult=2.0, force_regime=2)
    frame = aum_sweep(
        snap, book, scenario, [1e6, 1e7, 1e8, 1e9],
        horizon=8, n_paths=200, seed=9,
    )
    assert list(frame["survival"]) == sorted(frame["survival"], reverse=True)


def test_killer_shock_hits_loss_exactly_and_is_min_distance() -> None:
    rng = np.random.default_rng(0)
    n = 5
    mu = rng.normal(0.0, 1e-4, n)
    a = rng.normal(size=(n, n))
    cov = (a @ a.T) / n * 1e-4 + 1e-6 * np.eye(n)
    w = rng.dirichlet(np.ones(n))
    loss = 0.02
    killer = reverse.killer_shock(mu, cov, w, loss)
    assert float(w @ killer.shock) == pytest.approx(-loss, abs=1e-10)
    assert killer.loss == pytest.approx(loss)
    assert killer.tail_prob > 0.0
    assert killer.one_in_n == pytest.approx(1.0 / killer.tail_prob)
    inv_cov = np.linalg.inv(cov)
    for _ in range(200):
        raw = rng.normal(0.0, 0.05, n)
        alt = raw - ((w @ raw + loss) / (w @ w)) * w
        distance = math.sqrt(float((alt - mu) @ inv_cov @ (alt - mu)))
        assert distance >= killer.distance - 1e-9


def test_liquidation_cost_monotone_concave_in_aum() -> None:
    weights = pd.Series({"A": 0.6, "B": 0.4})
    profiles = {
        "A": liquidity.AdvProfile("A", 1e7, 1e6, True, 0.02, 0.001),
        "B": liquidity.AdvProfile("B", 5e6, 5e5, True, 0.03, 0.002),
    }
    aums = np.linspace(1e6, 1e9, 25)
    costs = np.array(
        [liquidity.liquidation_cost_fraction(float(aum), weights, profiles) for aum in aums]
    )
    first_diff = np.diff(costs)
    assert np.all(first_diff >= -1e-12)
    assert np.all(np.diff(first_diff) <= 1e-12)
    assert costs[-1] > costs[0]


def test_liquidation_adv_floor(snap: snapshot.Snapshot) -> None:
    positive = np.linspace(1e6, 2e6, 80)
    volumes = np.concatenate([positive, np.zeros(25)])
    adv, floor = liquidity.adv_from_dollar_volume(pd.Series(volumes), lookback=21)
    expected_floor = float(np.percentile(positive, 5))
    assert floor == pytest.approx(expected_floor)
    assert adv == pytest.approx(floor)
    profiles = liquidity.adv_profiles(snap, ["SPY", "^VIX", "^NSEI"])
    assert profiles["SPY"].tradable
    assert profiles["SPY"].adv > 0.0
    assert not profiles["^VIX"].tradable
    assert profiles["^VIX"].adv == 0.0
    assert not profiles["^NSEI"].tradable


def test_cvar_hedge_reduces_cvar_within_budget() -> None:
    rng = np.random.default_rng(3)
    n = 3000
    book_pnl = rng.normal(-0.001, 0.02, n)
    hedge_pnl = np.column_stack([
        -0.9 * book_pnl + rng.normal(0.0, 0.004, n),
        -0.2 * book_pnl + rng.normal(0.0, 0.010, n),
    ])
    cost = np.array([0.005, 0.002])
    budget = 0.5
    bounds = (0.0, 2.0)
    weights = hedge.cvar_hedge(book_pnl, hedge_pnl, cost, budget, bounds, alpha=0.95)
    assert np.all(weights >= bounds[0] - 1e-8)
    assert np.all(weights <= bounds[1] + 1e-8)
    assert float(cost @ np.abs(weights)) <= budget + 1e-7
    before = hedge.cvar_loss(book_pnl, 0.95)
    after = hedge.cvar_loss(book_pnl + hedge_pnl @ weights, 0.95)
    assert after < before
    assert hedge.bs_put_price(100.0, 95.0, 0.02, 0.20, 0.1) > 0.0


def test_covid_scenario_uses_real_btc_jump(snap: snapshot.Snapshot) -> None:
    frame = pd.read_parquet(FIXTURES / "binance_klines.parquet")
    expected: dict[str, float] = {}
    for symbol, ticker in (("BTCUSDT", "BTC-USD"), ("ETHUSDT", "ETH-USD")):
        sub = frame[frame["symbol"] == symbol].copy()
        sub["day"] = pd.to_datetime(sub["open_time"], utc=True).dt.date.astype(str)
        close = sub.sort_values("day").set_index("day")["close"].astype(float)
        expected[ticker] = float(close.loc["2020-03-12"] / close.loc["2020-03-11"] - 1.0)
    scenario = scenarios.calibrate_covid_2020(snap)
    jumps = {ticker: value for ticker, _day, value in scenario.jumps}
    assert jumps["BTC-USD"] == pytest.approx(expected["BTC-USD"], rel=1e-12)
    assert jumps["ETH-USD"] == pytest.approx(expected["ETH-USD"], rel=1e-12)
    bars = snapshot.bars_tr(snap, ["BTC-USD"]).sort_values("session_date").reset_index(drop=True)
    returns = bars["close_tr"].astype(float).pct_change()
    days = pd.to_datetime(bars["session_date"]).dt.date
    snapshot_jump = float(returns[days == date(2020, 3, 12)].iloc[0])
    assert jumps["BTC-USD"] == pytest.approx(snapshot_jump, rel=1e-12)


def test_scenario_provenance_recorded(
    snap: snapshot.Snapshot, book: pd.Series, library: dict[str, scenarios.Scenario]
) -> None:
    assert set(library) == set(scenarios.SCENARIO_ORDER)
    for name, scenario in library.items():
        assert scenario.name == name
        assert "window=" in scenario.provenance
        digest = scenario.provenance.split("hash=")[1].split(";")[0]
        assert len(digest) == 64
        assert scenario.vol_mult > 0.0
        assert scenario.adv_mult > 0.0
        assert scenario.spread_mult >= 1.0
    assert library["corr_snap_0_9"].corr_target == 0.9
    assert library["corr_snap_0_9"].corr_blend == 1.0
    assert library["gfc_2008_liquidity"].adv_mult < 1.0
    assert library["gfc_2008_liquidity"].spread_mult > 1.0
    assert any(t == "BTC-USD" for t, _d, _v in library["covid_2020"].jumps)
    spill_tickers = {t for t, _day, _v in library["india_us_spillover"].jumps}
    assert any(t in ("^GSPC", "SPY") for t in spill_tickers)
    assert any(t in ("^NSEI", "RELIANCE.NS") for t in spill_tickers)


def test_rolling_dy_exposes_total_directional(snap: snapshot.Snapshot) -> None:
    frame = spillover.rolling_dy(snap, ["AAPL", "RELIANCE.NS"], window=60, lags=1)
    assert len(frame) > 0
    for prefix in ("to", "from", "net"):
        for ticker in ("AAPL", "RELIANCE.NS"):
            assert f"{prefix}_{ticker}" in frame.columns
    last = frame.iloc[-1]
    assert last["net_AAPL"] == pytest.approx(last["from_AAPL"] - last["to_AAPL"])
    info = align.info_clock_returns(snap, ["AAPL", "RELIANCE.NS"])
    assert info.index.name == "close_utc"
