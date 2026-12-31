from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from shastralab.api.app import create_app
from shastralab.paper.book import rebalance_strategy, tick
from shastralab.pit import leakage, snapshot
from shastralab.quant import (
    CostModel,
    ExecutionConfig,
    backtest_portfolio,
    backtest_positions,
    run_event_backtest,
    walk_forward_evaluate,
    walk_forward_positions,
    walk_forward_splits,
)
from shastralab.quant.backtest import _volume_impact_bps, momentum_signal
from shastralab.quant.execution import LEGACY_COSTS
from shastralab.strategy import (
    StrategySpec,
    leakage_signal,
    market_panel,
    optimize,
    xs_momentum,
)
from tests.v4.test_paper import _approved

IDX = pd.bdate_range("2021-01-01", periods=120)
RNG = np.random.default_rng(0)
PX = pd.DataFrame(
    100 * np.exp(np.cumsum(RNG.normal(0, 0.01, (120, 3)), 0)),
    IDX,
    list("ABC"),
)
FREE = ExecutionConfig(CostModel(0.0, 0.0), max_participation=None)


def _mom(history: pd.DataFrame, current: pd.Series | dict[str, float]) -> dict[str, float]:
    return {"A": momentum_signal(history["A"])}


def _parity_result(cm: CostModel) -> tuple[np.ndarray, pd.Series]:
    pos = walk_forward_positions(PX["A"], momentum_signal)
    ref = backtest_positions(PX["A"], pos.shift(1).fillna(0.0), cost_model=cm).net_returns
    res = run_event_backtest(
        PX[["A"]],
        _mom,
        execution="next_close",
        config=ExecutionConfig(cm, max_participation=None),
    )
    nav, costs = res.nav.to_numpy(), res.costs.to_numpy()
    rec = (nav[1:] + costs[1:]) / nav[:-1] - 1 - costs[:-1] / (nav[:-1] + costs[:-1])
    return rec, ref


def test_rate_bps_matches_vectorized() -> None:
    model = CostModel(volume_impact_bps=50.0)
    rate = model.rate_bps(0.25, 1.0)
    assert rate == pytest.approx(15.0 + 25.0)
    impact = _volume_impact_bps(
        pd.Series([0.25]), pd.Series([1.0]), pd.Index([0]), 50.0
    )
    assert rate == pytest.approx(float(impact.iloc[0]) + 15.0)


def test_parity_zero_cost() -> None:
    rec, ref = _parity_result(CostModel(0.0, 0.0))
    assert np.max(np.abs(rec - ref.to_numpy())) < 1e-10


def test_parity_with_costs() -> None:
    rec, ref = _parity_result(CostModel())
    assert np.max(np.abs(rec - ref.to_numpy())) < 1e-4


def test_parity_multi_asset() -> None:
    def constant(history: pd.DataFrame, current: dict[str, float]) -> dict[str, float]:
        return {str(ticker): 1.0 / 3.0 for ticker in history.columns}

    res = run_event_backtest(
        PX, constant, execution="next_close", warmup=3, config=FREE
    )
    ref = backtest_portfolio(
        PX,
        "equal",
        rebalance_freq=1,
        lookback=4,
        cost_model=CostModel(0.0, 0.0),
    )
    diff = np.abs(res.net_returns.iloc[1:].to_numpy() - ref.net_returns.to_numpy())
    assert np.max(diff) < 1e-10


def test_fill_ledger_reconciles() -> None:
    res = run_event_backtest(
        PX[["A"]],
        _mom,
        execution="next_close",
        config=ExecutionConfig(CostModel(), max_participation=None),
    )
    cash, qty = 1.0, {"A": 0.0}
    for fill in res.fills:
        notional = fill.quantity * fill.price
        cash -= notional + abs(notional) * fill.cost_bps / 1e4
        qty[fill.ticker] += fill.quantity
    final_nav = cash + qty["A"] * float(PX["A"].iloc[-1])
    assert final_nav == pytest.approx(float(res.nav.iloc[-1]), rel=0, abs=1e-12)


def test_next_open_execution() -> None:
    open_ = PX * 0.99

    def constant(history: pd.DataFrame, current: dict[str, float]) -> dict[str, float]:
        return {str(ticker): 1.0 / 3.0 for ticker in history.columns}

    res = run_event_backtest(
        PX, constant, open_=open_, execution="next_open", config=FREE
    )
    first = res.fills[0]
    assert first.ts == IDX[1]
    assert first.price == pytest.approx(float(open_.iloc[1][first.ticker]))
    assert all(fill.ts > fill.decided_at for fill in res.fills)


def test_partial_fill() -> None:
    dv = pd.DataFrame(1e6, index=IDX, columns=PX.columns)

    def target(history: pd.DataFrame, current: dict[str, float]) -> dict[str, float]:
        return {"A": 1.0}

    res = run_event_backtest(
        PX[["A"]],
        target,
        execution="next_close",
        dollar_volume=dv[["A"]],
        config=ExecutionConfig(aum=1e7, max_participation=0.10),
    )
    first = res.fills[0]
    assert first.partial
    assert first.quantity * first.price * 1e7 == pytest.approx(1e5, rel=1e-9)


def test_turnover_cap() -> None:
    flat = pd.DataFrame({"A": 100.0}, index=IDX)

    def target(history: pd.DataFrame, current: dict[str, float]) -> dict[str, float]:
        return {"A": 1.0}

    res = run_event_backtest(
        flat,
        target,
        execution="next_close",
        config=ExecutionConfig(
            CostModel(0.0, 0.0, max_turnover=0.25), max_participation=None
        ),
    )
    assert np.allclose(res.weights["A"].iloc[1:4].to_numpy(), [0.25, 0.50, 0.75])


def test_strategy_sees_prefix_only() -> None:
    seen: list[pd.DataFrame] = []

    def recording(history: pd.DataFrame, current: dict[str, float]) -> dict[str, float]:
        seen.append(history.copy())
        return {"A": 0.0}

    run_event_backtest(
        PX,
        recording,
        execution="next_close",
        warmup=3,
        rebalance_every=4,
        config=FREE,
    )
    decisions = list(range(3, len(PX), 4))
    assert [len(history) for history in seen] == [i + 1 for i in decisions]
    assert all(
        history.index[-1] == IDX[i]
        for history, i in zip(seen, decisions, strict=True)
    )


def test_walk_forward_splits() -> None:
    folds = list(walk_forward_splits(120, 5, 5, 5))
    assert len(folds) == 5
    tests: list[np.ndarray] = []
    for train, test in folds:
        assert int(train.max()) == int(test.min()) - 11
        assert int(train.max()) < int(test.min())
        tests.append(test)
    for left, right in zip(tests, tests[1:], strict=False):
        assert int(left.max()) < int(right.min())
    assert sum(len(test) for test in tests) == 100
    capped = list(walk_forward_splits(120, 5, 5, 5, max_train_size=10))
    assert all(len(train) <= 10 for train, _ in capped)
    with pytest.raises(ValueError):
        walk_forward_splits(20, 5, 5, 5)


def test_walk_forward_selects() -> None:
    rng = np.random.default_rng(7)
    index = pd.bdate_range("2020-01-01", periods=240)
    returns = pd.DataFrame(
        {
            "good": rng.normal(0.01, 0.002, len(index)),
            "bad": rng.normal(-0.01, 0.002, len(index)),
        },
        index=index,
    )
    result = walk_forward_evaluate(returns, n_splits=4, purge=5, embargo=5)
    assert all(selected == "good" for selected in result.selected)
    assert result.pbo == 0.0


def test_engine_passes_leakage_audit() -> None:
    cert = leakage.audit(
        leakage_signal(xs_momentum, ["AAPL", "GLD", "MSFT", "SPY", "TLT"]),
        "x",
        datetime(2022, 1, 2, tzinfo=UTC),
        n_probes=2,
    )
    assert cert.verdict == "ZERO_LEAKAGE_DETECTED"
    assert cert.canary_detected


def test_leaky_wrapper_caught() -> None:
    base = leakage_signal(xs_momentum, ["AAPL", "GLD", "MSFT", "SPY", "TLT"])

    def leaky(bars: pd.DataFrame) -> pd.Series:
        return base(bars).groupby(level=1).shift(-1)

    cert = leakage.audit(
        leaky, "x", datetime(2022, 1, 2, tzinfo=UTC), n_probes=2
    )
    assert cert.verdict == "LEAKAGE_DETECTED"


def test_optimizer_causal_across_split() -> None:
    spec = StrategySpec()
    cutoff = datetime(2020, 8, 20, 23, 59, tzinfo=UTC)
    with snapshot.freeze(cutoff) as snap:
        panel_before = market_panel(
            snapshot.bars_tr(snap, spec.tickers), spec.tickers
        )
    with snapshot.freeze(datetime(2022, 1, 2, tzinfo=UTC)) as snap:
        bars = snapshot.bars_tr(snap, spec.tickers)
    dates = pd.to_datetime(bars["session_date"]).dt.date
    panel_after = market_panel(bars[dates <= date(2020, 8, 20)], spec.tickers)
    first = optimize(panel_before.close, spec).target_weights
    second = optimize(panel_after.close, spec).target_weights
    assert max(abs(first[ticker] - second[ticker]) for ticker in first) < 1e-6


def test_shared_path_paper_equals_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tickers = ["AAPL", "MSFT", "SPY"]
    t0 = datetime(2021, 6, 1, 22, 0, tzinfo=UTC)
    t1 = datetime(2021, 6, 2, 22, 0, tzinfo=UTC)
    v4, ledger, receipt_hash = _approved(tmp_path, monkeypatch, weights={})
    spec = StrategySpec(
        name="xs_momentum", sectors={ticker: "US" for ticker in tickers}
    )
    rebalance_strategy(t0, spec, receipt_hash, v4_path=v4, ledger_path=ledger)
    report = tick(t1, v4_path=v4, ledger_path=ledger)
    with snapshot.freeze(t0) as snap0:
        panel_t0 = market_panel(snapshot.bars_tr(snap0, tickers), tickers)
    with snapshot.freeze(t1) as snap1:
        panel_t1 = market_panel(snapshot.bars_tr(snap1, tickers), tickers)
    targets = xs_momentum(panel_t0.close, {})

    def strategy(history: pd.DataFrame, current: dict[str, float]) -> dict[str, float]:
        return targets

    res = run_event_backtest(
        panel_t1.close.iloc[-2:],
        strategy,
        open_=panel_t1.open.iloc[-2:],
        dollar_volume=panel_t1.dollar_volume.iloc[-2:],
        execution="next_open",
        config=ExecutionConfig(LEGACY_COSTS, max_participation=None),
    )
    paper_fills = {fill.ticker: fill for fill in report.fills}
    engine_fills = {fill.ticker: fill for fill in res.fills}
    assert set(paper_fills) == set(engine_fills)
    for ticker, paper_fill in paper_fills.items():
        engine_fill = engine_fills[ticker]
        assert paper_fill.quantity == pytest.approx(engine_fill.quantity, rel=1e-9)
        assert paper_fill.fill_price == pytest.approx(engine_fill.price, rel=1e-9)
    assert report.nav == pytest.approx(float(res.nav.iloc[-1]), rel=1e-9)


def test_api_backtest_and_cv(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    resp = client.post(
        "/api/v5/backtest/event", json={"spec": {"name": "xs_momentum"}}
    )
    assert resp.status_code == 200
    assert resp.json()["equity"]
    cv = client.post(
        "/api/v5/cv/walk-forward",
        json={
            "spec": {"rebalance_every": 126},
            "risk_aversions": [1, 2],
            "n_splits": 2,
        },
    )
    assert cv.status_code == 200
    assert len(cv.json()["selected"]) == 2
    bad = client.post(
        "/api/v5/cv/walk-forward",
        json={
            "spec": {"rebalance_every": 1},
            "risk_aversions": [1, 2],
            "n_splits": 2,
        },
    )
    assert bad.status_code == 422
