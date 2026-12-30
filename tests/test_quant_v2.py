import math

import numpy as np
import pandas as pd
import pytest

from shastralab.data.market import synthetic_prices
from shastralab.quant import (
    CostModel,
    backtest_portfolio,
    backtest_positions,
    benjamini_hochberg,
    compare_strategies,
    cpcv_evaluate,
    cpcv_splits,
    deflated_sharpe_ratio,
    equal_weight,
    holm_bonferroni,
    hrp_weights,
    max_drawdown,
    risk_parity_weights,
    sharpe_ratio,
    turnover_penalized_weights,
)


def _bdays(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-01", periods=n)


def _prices(n: int = 120, seed: int = 21, sd: float = 0.012) -> pd.Series:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0004, sd, n)
    return pd.Series(100.0 * np.cumprod(1.0 + returns), index=_bdays(n))


def _strategies(n: int = 420, seed: int = 3) -> dict[str, pd.Series]:
    rng = np.random.default_rng(seed)
    index = _bdays(n)
    factor = rng.normal(0.0, 0.008, n)
    return {
        "momentum": pd.Series(
            0.0006 + 0.7 * factor + rng.normal(0.0, 0.004, n), index=index
        ),
        "value": pd.Series(
            0.0003 - 0.2 * factor + rng.normal(0.0, 0.006, n), index=index
        ),
        "carry": pd.Series(
            0.0009 + 0.1 * factor + rng.normal(0.0, 0.007, n), index=index
        ),
        "noise": pd.Series(rng.normal(0.0, 0.01, n), index=index),
    }


def _block_returns(n: int = 260, seed: int = 13) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = _bdays(n)
    high = rng.normal(0.0, 0.035, n)
    low = rng.normal(0.0, 0.008, n)
    data = {}
    for i in range(3):
        data[f"H{i + 1}"] = high + rng.normal(0.0, 0.004, n)
    for i in range(3):
        data[f"L{i + 1}"] = low + rng.normal(0.0, 0.001, n)
    return pd.DataFrame(data, index=index)


# --------------------------------------------------------- execution costs


def test_legacy_float_args_match_cost_model():
    prices = _prices(80)
    positions = pd.Series(1.0, index=prices.index)
    legacy = backtest_positions(prices, positions, cost_bps=10.0, slippage_bps=5.0)
    modeled = backtest_positions(
        prices, positions, cost_model=CostModel(cost_bps=10.0, slippage_bps=5.0)
    )
    pd.testing.assert_series_equal(legacy.net_returns, modeled.net_returns)
    assert legacy.metrics == modeled.metrics


def test_volume_slippage_bid_ask_and_higher_volume_reduces_cost():
    prices = _prices(100, seed=7)
    positions = pd.Series(1.0, index=prices.index)
    model = CostModel(
        cost_bps=0.0, slippage_bps=0.0, bid_ask_bps=5.0, volume_impact_bps=100.0
    )
    low_volume = pd.Series(1.0, index=prices.index)
    high_volume = pd.Series(1_000_000.0, index=prices.index)
    low = backtest_positions(prices, positions, volumes=low_volume, cost_model=model)
    high = backtest_positions(prices, positions, volumes=high_volume, cost_model=model)

    no_cost = backtest_positions(prices, positions, cost_bps=0.0, slippage_bps=0.0)
    bid_only = backtest_positions(
        prices,
        positions,
        cost_model=CostModel(cost_bps=0.0, slippage_bps=0.0, bid_ask_bps=5.0),
    )
    assert bid_only.net_returns.iloc[0] == pytest.approx(
        no_cost.net_returns.iloc[0] - 5.0 / 1e4
    )
    assert low.metrics.total_return < high.metrics.total_return < no_cost.metrics.total_return
    # Low volume participation is capped at 100% ADV: 5bps half-spread + 100bps impact.
    assert low.net_returns.iloc[0] == pytest.approx(
        no_cost.net_returns.iloc[0] - (5.0 + 100.0) / 1e4
    )


def test_max_turnover_caps_every_position_change():
    prices = _prices(30, seed=9)
    positions = pd.Series(1.0, index=prices.index)
    result = backtest_positions(
        prices,
        positions,
        cost_model=CostModel(cost_bps=0.0, slippage_bps=0.0, max_turnover=0.25),
    )
    turnover = result.positions.diff().abs()
    turnover.iloc[0] = abs(result.positions.iloc[0])
    assert (turnover <= 0.25 + 1e-12).all()
    np.testing.assert_allclose(
        result.positions.iloc[:5].to_numpy(), [0.25, 0.5, 0.75, 1.0, 1.0]
    )
    uncapped = backtest_positions(prices, positions, cost_bps=0.0, slippage_bps=0.0)
    assert uncapped.positions.iloc[0] == pytest.approx(1.0)

    alternating = pd.Series(
        np.where(np.arange(len(prices)) % 2 == 0, 1.0, 0.0), index=prices.index
    )
    capped_alt = backtest_positions(
        prices,
        alternating,
        cost_model=CostModel(cost_bps=0.0, slippage_bps=0.0, max_turnover=0.2),
    )
    alt_turnover = capped_alt.positions.diff().abs()
    alt_turnover.iloc[0] = abs(capped_alt.positions.iloc[0])
    assert (alt_turnover <= 0.2 + 1e-12).all()


# ---------------------------------------------------------------------- CPCV


def test_cpcv_split_count_overlap_and_purge_embargo_gaps():
    n, n_groups, k_test, purge, embargo = 120, 6, 2, 5, 7
    splits = list(cpcv_splits(n, n_groups, k_test, purge, embargo))
    assert len(splits) == math.comb(n_groups, k_test)
    appearances = np.zeros(n, dtype=int)
    for train, test in splits:
        assert len(np.intersect1d(train, test)) == 0
        assert len(test) == 40
        assert np.all(np.diff(test) > 0)
        appearances[test] += 1
        runs = np.split(test, np.flatnonzero(np.diff(test) > 1) + 1)
        for run in runs:
            start, end = int(run[0]), int(run[-1])
            left = train[train < start]
            right = train[train > end]
            if len(left):
                assert start - int(left.max()) > purge
            if len(right):
                assert int(right.min()) - end > purge
                assert int(right.min()) - end > embargo
    assert np.all(appearances == math.comb(n_groups - 1, k_test - 1))


def test_cpcv_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        list(cpcv_splits(20, n_groups=2, k_test_groups=1, purge=-1))
    with pytest.raises(ValueError):
        list(cpcv_splits(5, n_groups=6, k_test_groups=2))
    with pytest.raises(ValueError):
        list(cpcv_splits(30, n_groups=4, k_test_groups=4))


def test_cpcv_evaluate_pbo_and_dataframe_input():
    strategies = _strategies()
    result = cpcv_evaluate(
        strategies, n_groups=6, k_test_groups=2, purge=5, embargo=5
    )
    assert result.n_splits == math.comb(6, 2)
    assert list(result.is_sharpe.columns) == list(strategies)
    assert list(result.oos_sharpe.columns) == list(strategies)
    assert result.oos_sharpe.shape == (15, len(strategies))
    assert result.oos_sharpe_distribution is result.oos_sharpe
    assert 0.0 <= result.pbo <= 1.0

    from_frame = cpcv_evaluate(
        pd.DataFrame(strategies), n_groups=6, k_test_groups=2, purge=5, embargo=5
    )
    pd.testing.assert_frame_equal(result.is_sharpe, from_frame.is_sharpe)
    pd.testing.assert_frame_equal(result.oos_sharpe, from_frame.oos_sharpe)
    assert result.pbo == from_frame.pbo

    identical = {name: strategies["momentum"] for name in ("a", "b", "c")}
    assert cpcv_evaluate(identical, purge=5, embargo=5).pbo == 0.0


def test_compare_strategies_dsr_pbo_and_adjusted_pvalues():
    strategies = _strategies()
    result = compare_strategies(
        strategies, n_groups=6, k_test_groups=2, purge=5, embargo=5
    )
    table = result.to_dataframe()
    pd.testing.assert_frame_equal(table, result.table)
    assert result.pbo == result.cpcv.pbo
    assert list(table["strategy"]) == list(strategies)
    required = {
        "sharpe",
        "cagr",
        "max_drawdown",
        "deflated_sharpe",
        "pbo",
        "p_value",
        "p_value_holm",
        "p_value_bh",
    }
    assert required <= set(table.columns)
    n_trials = len(strategies)
    for _, row in table.iterrows():
        series = strategies[str(row["strategy"])]
        assert row["sharpe"] == pytest.approx(sharpe_ratio(series))
        assert row["max_drawdown"] == pytest.approx(max_drawdown(series))
        assert row["deflated_sharpe"] == pytest.approx(
            deflated_sharpe_ratio(series, n_trials=n_trials)
        )
        assert row["pbo"] == pytest.approx(result.pbo)
        assert 0.0 <= row["p_value"] <= 1.0
        assert row["p_value_holm"] >= row["p_value"] - 1e-12
        assert row["p_value_bh"] >= row["p_value"] - 1e-12
        assert row["p_value_holm"] <= 1.0 + 1e-12
        assert row["p_value_bh"] <= 1.0 + 1e-12
    adjusted_holm = table["p_value_holm"].to_numpy()
    adjusted_bh = table["p_value_bh"].to_numpy()
    assert np.all(adjusted_bh <= adjusted_holm + 1e-12)


def test_holm_and_benjamini_hochberg_known_values():
    p_values = np.array([0.01, 0.04, 0.03, 0.005])
    expected_holm = np.array([0.03, 0.06, 0.06, 0.02])
    expected_bh = np.array([0.02, 0.04, 0.04, 0.02])
    np.testing.assert_allclose(holm_bonferroni(p_values), expected_holm)
    np.testing.assert_allclose(benjamini_hochberg(p_values), expected_bh)


# ----------------------------------------------------------------- portfolio


def test_allocators_long_only_sum_to_one_and_hrp_beats_equal_weight_variance():
    returns = _block_returns()
    for allocator in (equal_weight, risk_parity_weights, hrp_weights):
        weights = allocator(returns)
        assert list(weights.index) == list(returns.columns)
        assert (weights >= -1e-12).all()
        assert float(weights.sum()) == pytest.approx(1.0)

    rp = risk_parity_weights(returns)
    cov = returns.cov().to_numpy(dtype=float)
    contributions = rp.to_numpy() * (cov @ rp.to_numpy())
    assert float(contributions.max() / contributions.min()) == pytest.approx(1.0, rel=1e-3)

    equal = equal_weight(returns)
    hrp = hrp_weights(returns)
    assert hrp[["L1", "L2", "L3"]].sum() > hrp[["H1", "H2", "H3"]].sum()
    data = returns.to_numpy(dtype=float)
    equal_var = float(np.var(data @ equal.to_numpy()))
    hrp_var = float(np.var(data @ hrp.to_numpy()))
    assert hrp_var < equal_var


def test_turnover_penalty_reduces_weight_change_from_previous_weights():
    returns = _block_returns(seed=14)
    for column, drift in {
        "H1": 0.0005,
        "H2": 0.0004,
        "H3": 0.0003,
        "L1": -0.0002,
        "L2": -0.0002,
        "L3": -0.0002,
    }.items():
        returns[column] = returns[column] + drift
    prev = pd.Series(1.0 / len(returns.columns), index=returns.columns)
    unpenalized = turnover_penalized_weights(
        returns, prev_weights=prev, risk_aversion=1.0, turnover_penalty=0.0
    )
    penalized = turnover_penalized_weights(
        returns, prev_weights=prev, risk_aversion=1.0, turnover_penalty=2.0
    )
    for weights in (unpenalized, penalized):
        assert (weights >= -1e-12).all()
        assert float(weights.sum()) == pytest.approx(1.0)
    unpenalized_turnover = float(np.abs(unpenalized - prev).sum())
    penalized_turnover = float(np.abs(penalized - prev).sum())
    assert unpenalized_turnover > 0.05
    assert penalized_turnover < unpenalized_turnover
    default_prev = turnover_penalized_weights(returns)
    assert default_prev.sum() == pytest.approx(1.0)
    assert (default_prev >= -1e-12).all()


def test_walk_forward_portfolio_backtest_metrics_and_weights():
    prices = synthetic_prices(seed=11, n_days=160)
    result = backtest_portfolio(
        prices,
        allocator="hrp",
        rebalance_freq=21,
        lookback=42,
        cost_model=CostModel(cost_bps=10.0, slippage_bps=5.0, bid_ask_bps=2.0),
    )
    tickers = sorted(str(t) for t in prices["ticker"].unique())
    n_dates = int(prices["date"].nunique())
    assert list(result.weights.columns) == tickers
    assert len(result.weights) == len(result.net_returns) == len(result.equity) == n_dates - 1
    assert (result.weights.to_numpy() >= -1e-12).all()
    assert (result.weights.sum(axis=1) <= 1.0 + 1e-9).all()
    assert (result.weights.iloc[:42].sum(axis=1) == 0.0).all()
    assert result.weights.iloc[42].sum() == pytest.approx(1.0)
    assert np.isfinite(result.net_returns.to_numpy()).all()
    np.testing.assert_allclose(
        result.equity.to_numpy(), np.cumprod(1.0 + result.net_returns.to_numpy())
    )
    assert result.metrics.total_return == pytest.approx(float(result.equity.iloc[-1] - 1.0))
    assert result.metrics.sharpe == pytest.approx(sharpe_ratio(result.net_returns))
    assert result.metrics.max_drawdown == pytest.approx(max_drawdown(result.net_returns))
    assert result.metrics.n_trades > 0


def test_portfolio_backtest_is_walk_forward_and_charges_costs():
    prices = synthetic_prices(seed=12, n_days=100)
    cut = 75
    dates = sorted(prices["date"].unique())
    modified = prices.copy()
    modified.loc[modified["date"] >= dates[cut], ["close", "adj_close"]] *= 1.5
    common = {"allocator": "risk_parity", "rebalance_freq": 10, "lookback": 30}
    base = backtest_portfolio(prices, cost_bps=0.0, slippage_bps=0.0, **common)
    changed = backtest_portfolio(modified, cost_bps=0.0, slippage_bps=0.0, **common)
    pd.testing.assert_frame_equal(base.weights.iloc[:cut], changed.weights.iloc[:cut])
    pd.testing.assert_series_equal(
        base.net_returns.iloc[: cut - 1], changed.net_returns.iloc[: cut - 1]
    )

    free = backtest_portfolio(prices, cost_bps=0.0, slippage_bps=0.0, **common)
    costly = backtest_portfolio(prices, cost_bps=50.0, slippage_bps=10.0, **common)
    assert costly.metrics.total_return < free.metrics.total_return
    assert costly.metrics.n_trades >= free.metrics.n_trades


def test_portfolio_backtest_accepts_wide_prices_and_callable_allocator():
    prices = synthetic_prices(seed=13, n_days=90)
    wide = prices.pivot(index="date", columns="ticker", values="adj_close")
    result = backtest_portfolio(
        wide,
        allocator=equal_weight,
        rebalance_freq=15,
        lookback=30,
        cost_bps=5.0,
        slippage_bps=2.0,
    )
    assert list(result.weights.columns) == list(wide.columns)
    assert len(result.net_returns) == len(wide) - 1
    assert result.weights.iloc[30].sum() == pytest.approx(1.0)
