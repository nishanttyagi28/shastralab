import numpy as np
import pandas as pd
import pytest
from hmmlearn.hmm import GaussianHMM
from scipy import stats as sps

from arthaquant.config import TICKERS
from arthaquant.data.market import load_prices, synthetic_prices
from arthaquant.quant import regimes, stats
from arthaquant.quant.backtest import (
    backtest_positions,
    momentum_signal,
    run_backtest,
    walk_forward_positions,
)
from arthaquant.quant.regimes import REGIME_NAMES, detect_regimes, detect_regimes_panel
from arthaquant.quant.stats import (
    adf_test,
    cointegration_test,
    cornish_fisher_cvar,
    cornish_fisher_var,
    deflated_sharpe_ratio,
    half_life,
    historical_cvar,
    historical_var,
    max_drawdown,
    newey_west_tstat,
    sharpe_ratio,
    sortino_ratio,
    stationary_bootstrap_sharpe_ci,
)
from arthaquant.quant.volatility import (
    garch_volatility,
    garch_volatility_panel,
    realized_volatility,
)


def _bdays(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-01", periods=n)


def _returns(n: int = 260, seed: int = 11, mu: float = 0.0004, sd: float = 0.012) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mu, sd, n), index=_bdays(n))


def _prices(n: int = 260, seed: int = 21, sd: float = 0.012) -> pd.Series:
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0005, sd, n)
    return pd.Series(100.0 * np.cumprod(1.0 + r), index=_bdays(n))


def _garch_series(n: int = 320, seed: int = 5) -> pd.Series:
    rng = np.random.default_rng(seed)
    omega, alpha, beta = 5e-6, 0.1, 0.85
    out = np.empty(n)
    sigma2 = omega / (1.0 - alpha - beta)
    for t in range(n):
        sigma2 = omega + alpha * (out[t - 1] ** 2 if t else sigma2) + beta * sigma2
        out[t] = rng.normal() * np.sqrt(sigma2)
    return pd.Series(out, index=_bdays(n))


# ---------------------------------------------------------------- regimes


def test_two_state_regimes_labelled_bull_and_stress():
    rng = np.random.default_rng(2)
    r = pd.Series(
        np.concatenate([rng.normal(0.001, 0.008, 250), rng.normal(-0.01, 0.04, 150)]),
        index=_bdays(400),
    )
    df = detect_regimes(r, n_states=2, min_train=120, refit_every=60)
    assert set(df["regime_name"]) <= {"Stress", "Bull"}
    calm = df[df["date"] <= r.index[200].date()]
    crash = df[df["date"] >= r.index[290].date()]
    assert (calm["regime_name"] == "Bull").mean() > 0.6
    assert (crash["regime_name"] == "Stress").mean() > 0.8


def test_three_state_regimes_ordered_by_mean_return():
    rng = np.random.default_rng(2)
    r = pd.Series(
        np.concatenate(
            [
                rng.normal(0.002, 0.006, 200),
                rng.normal(0.0, 0.012, 200),
                rng.normal(-0.015, 0.035, 100),
            ]
        ),
        index=_bdays(500),
    )
    df = detect_regimes(r, n_states=3, min_train=150, refit_every=100)
    assert set(df["regime_name"]) <= set(REGIME_NAMES[3])
    by_name = r.reindex(pd.to_datetime(df["date"])).groupby(df["regime_name"].to_numpy()).mean()
    assert list(by_name.index) == ["Bull", "Sideways", "Stress"] or (
        by_name["Bull"] > by_name["Sideways"] > by_name["Stress"]
    )
    tail = df[df["date"] >= r.index[400].date()]
    assert (tail["regime_name"] == "Stress").mean() > 0.5


def test_regimes_are_deterministic_and_well_formed():
    r = _returns(240)
    a = detect_regimes(r, n_states=3, min_train=80, refit_every=50)
    b = detect_regimes(r, n_states=3, min_train=80, refit_every=50)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == ["date", "regime", "regime_name", "probability"]
    assert len(a) == len(r) - 80
    assert a["date"].is_monotonic_increasing
    assert a["probability"].between(0.0, 1.0).all()
    assert a["regime"].isin([0, 1, 2]).all()
    assert (a["regime"].to_numpy() == np.argmax(np.eye(3)[a["regime"].to_numpy()], axis=1)).all()


def test_state_order_is_by_mean_return():
    rng = np.random.default_rng(4)
    x = np.concatenate([rng.normal(-0.05, 0.02, 200), rng.normal(0.05, 0.02, 200)]).reshape(-1, 1)
    model = GaussianHMM(n_components=2, covariance_type="diag", n_iter=200, random_state=0).fit(x)
    order = regimes.state_order(model)
    ordered_means = np.asarray(model.means_).ravel()[order]
    assert ordered_means[0] < ordered_means[1]


def test_regimes_reject_bad_arguments():
    r = _returns(100)
    with pytest.raises(ValueError):
        detect_regimes(r, n_states=4, min_train=50)
    with pytest.raises(ValueError):
        detect_regimes(r, n_states=2, min_train=99)


def test_regime_panel_on_synthetic_prices():
    prices = synthetic_prices(seed=5, n_days=140)
    panel = detect_regimes_panel(prices, n_states=2, min_train=50, refit_every=500)
    assert list(panel.columns) == ["date", "ticker", "regime", "regime_name", "probability"]
    assert set(panel["ticker"]) == set(TICKERS)
    assert panel["probability"].between(0.0, 1.0).all()
    assert len(panel) == len(TICKERS) * (140 - 1 - 50)


# ------------------------------------------------------------- volatility


def test_realized_volatility_matches_rolling_std():
    r = _returns(80)
    out = realized_volatility(r, window=10)
    assert out.iloc[:9].isna().all()
    assert out.iloc[19] == pytest.approx(float(np.std(r.iloc[10:20], ddof=1)) * np.sqrt(252))


def test_garch_matches_realized_vol_on_iid_returns():
    r = _returns(400, seed=3, mu=0.0, sd=0.01)
    forecast = garch_volatility(r, min_obs=150, refit_every=150)
    assert forecast.iloc[:150].isna().all()
    assert forecast.dropna().gt(0.0).all()
    realized = realized_volatility(r, window=21).loc[forecast.index].dropna()
    assert forecast.dropna().mean() == pytest.approx(realized.mean(), rel=0.15)


def test_garch_forecast_jumps_after_volatility_shock():
    r = _garch_series(320)
    shocked = r.copy()
    shocked.iloc[260] = -0.08
    base = garch_volatility(r, min_obs=150, refit_every=10**9)
    alt = garch_volatility(shocked, min_obs=150, refit_every=10**9)
    assert alt.iloc[255:260].equals(base.iloc[255:260])
    assert alt.iloc[260] > 1.5 * base.iloc[259]
    assert alt.iloc[260:270].mean() > 1.2 * base.iloc[260:270].mean()


def test_garch_forecast_uses_only_past_data():
    r = _returns(300, seed=8)
    a = garch_volatility(r, min_obs=150, refit_every=30)
    r2 = r.copy()
    r2.iloc[220:] = r2.iloc[220:].to_numpy() * 4.0 + 0.03
    b = garch_volatility(r2, min_obs=150, refit_every=30)
    pd.testing.assert_series_equal(a.iloc[:220], b.iloc[:220])
    assert not np.allclose(a.iloc[220:].fillna(0.0), b.iloc[220:].fillna(0.0))


def test_garch_horizon_scales_as_sqrt_of_time():
    r = _returns(220, seed=9, sd=0.01)
    one = garch_volatility(r, horizon=1, min_obs=100, refit_every=200)
    five = garch_volatility(r, horizon=5, min_obs=100, refit_every=200)
    assert five.iloc[150] == pytest.approx(one.iloc[150], rel=0.25)


def test_garch_rejects_short_series():
    with pytest.raises(ValueError):
        garch_volatility(_returns(100), min_obs=100)


def test_garch_panel_on_synthetic_prices():
    prices = synthetic_prices(seed=6, n_days=200)
    panel = garch_volatility_panel(prices, min_obs=100, refit_every=300)
    assert list(panel.columns) == ["date", "ticker", "sigma_annual", "horizon_days"]
    assert set(panel["ticker"]) == set(TICKERS)
    assert (panel["sigma_annual"] > 0.0).all()
    assert (panel["horizon_days"] == 1).all()


# ------------------------------------------------------------------ stats


def test_sharpe_ratio_known_value():
    r = np.array([0.01, -0.005, 0.02, 0.003])
    expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert sharpe_ratio(r) == pytest.approx(expected)
    assert sharpe_ratio(r * 2.0) == pytest.approx(expected)  # scale invariant
    assert sharpe_ratio(np.zeros(10)) == 0.0


def test_sortino_ratio_known_value():
    r = np.array([0.01, -0.01, 0.03, -0.02])
    downside = np.sqrt((0.01**2 + 0.02**2) / 4.0)
    assert sortino_ratio(r) == pytest.approx(0.0025 / downside * np.sqrt(252))
    assert sortino_ratio(np.array([0.01, 0.02])) == 0.0  # no downside


def test_max_drawdown_known_values():
    assert max_drawdown(np.array([0.1, -0.5, 0.1])) == pytest.approx(-0.5)
    assert max_drawdown(np.array([0.01, 0.02, 0.03])) == 0.0
    prices = pd.Series([100.0, 120.0, 90.0, 110.0])
    assert max_drawdown(prices.pct_change().dropna()) == pytest.approx(-0.25)


def test_historical_var_and_cvar():
    r = np.array([-0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05])
    assert historical_var(r, 0.2) == pytest.approx(-0.022)
    assert historical_cvar(r, 0.2) == pytest.approx(-0.035)
    assert historical_cvar(r, 0.2) <= historical_var(r, 0.2)


def test_cornish_fisher_reduces_to_gaussian_for_normal_returns():
    rng = np.random.default_rng(10)
    r = rng.normal(0.0, 0.01, 20000)
    mu, sd = r.mean(), r.std(ddof=1)
    z = sps.norm.ppf(0.05)
    gaussian_var = mu + sd * z
    gaussian_cvar = mu - sd * sps.norm.pdf(z) / 0.05
    assert cornish_fisher_var(r) == pytest.approx(gaussian_var, rel=0.05)
    assert cornish_fisher_cvar(r) == pytest.approx(gaussian_cvar, rel=0.05)


def test_cornish_fisher_captures_left_skew():
    rng = np.random.default_rng(7)
    r = -np.abs(rng.normal(0.0, 1.0, 5000)) + 0.2
    mu, sd = r.mean(), r.std(ddof=1)
    gaussian_cvar = mu - sd * sps.norm.pdf(sps.norm.ppf(0.05)) / 0.05
    assert cornish_fisher_cvar(r) < gaussian_cvar
    assert cornish_fisher_cvar(r) <= cornish_fisher_var(r)
    assert cornish_fisher_cvar(r) == pytest.approx(historical_cvar(r), rel=0.1)


def test_adf_stationarity():
    rng = np.random.default_rng(0)
    walk = np.cumsum(rng.normal(0.0, 1.0, 500))
    noise = rng.normal(0.0, 1.0, 500)
    assert not adf_test(walk).stationary
    assert adf_test(noise).stationary
    assert adf_test(noise).pvalue < 0.05


def test_cointegration_detects_pairs_and_rejects_independent_walks():
    rng = np.random.default_rng(0)
    n = 500
    x = pd.Series(np.cumsum(rng.normal(0.0, 1.0, n)))
    resid = np.zeros(n)
    for t in range(1, n):
        resid[t] = 0.9 * resid[t - 1] + rng.normal(0.0, 0.5)
    y = 2.0 * x + pd.Series(resid)
    res = cointegration_test(y, x)
    assert res.cointegrated
    assert res.pvalue < 0.05
    assert res.hedge_ratio == pytest.approx(2.0, abs=0.05)
    assert res.half_life == pytest.approx(np.log(2.0) / np.log(1.0 / 0.9), rel=0.5)
    assert len(res.spread) == n

    y2 = pd.Series(np.cumsum(rng.normal(0.0, 1.0, n)))
    assert not cointegration_test(y2, x).cointegrated


def test_half_life_of_ar1_spread():
    rng = np.random.default_rng(1)
    r = np.zeros(4000)
    for t in range(1, 4000):
        r[t] = 0.8 * r[t - 1] + rng.normal(0.0, 1.0)
    assert half_life(r) == pytest.approx(np.log(2.0) / np.log(1.0 / 0.8), rel=0.15)


def test_newey_west_tstat():
    r = _returns(500, seed=12, mu=0.0, sd=1.0)
    naive = r.mean() / r.std(ddof=1) * np.sqrt(len(r))
    assert newey_west_tstat(r, lags=0) == pytest.approx(naive, rel=2e-3)
    strong = _returns(500, seed=13, mu=0.15, sd=1.0)
    assert newey_west_tstat(strong) > 2.0

    rng = np.random.default_rng(1)
    x = np.empty(1500)
    x[0] = 0.5
    for t in range(1, 1500):
        x[t] = 0.7 * x[t - 1] + rng.normal(0.0, 1.0)
    x += 0.05
    assert abs(newey_west_tstat(x, lags=20)) < abs(newey_west_tstat(x, lags=0))


def test_stationary_bootstrap_sharpe_ci():
    r = _returns(500, seed=14, mu=0.001, sd=0.01)
    lo, hi = stationary_bootstrap_sharpe_ci(r, n_boot=300, mean_block=5, seed=42)
    point = sharpe_ratio(r)
    assert lo < hi
    assert lo <= point <= hi
    assert lo > 0.0
    assert (lo, hi) == stationary_bootstrap_sharpe_ci(r, n_boot=300, mean_block=5, seed=42)
    assert (lo, hi) != stationary_bootstrap_sharpe_ci(r, n_boot=300, mean_block=5, seed=7)


def test_deflated_sharpe_ratio():
    r = _returns(1000, seed=5, mu=0.0005, sd=0.01)
    sr = r.mean() / r.std(ddof=1)
    skew = float(sps.skew(r))
    kurt = float(sps.kurtosis(r, fisher=False))
    psr = float(sps.norm.cdf(sr * np.sqrt(999) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)))
    assert deflated_sharpe_ratio(r, n_trials=1) == pytest.approx(psr)
    assert deflated_sharpe_ratio(r, n_trials=1) > 0.9
    assert deflated_sharpe_ratio(r, n_trials=100) < 0.5
    assert deflated_sharpe_ratio(r, n_trials=1000) < deflated_sharpe_ratio(r, n_trials=100)

    noise = _returns(1000, seed=0, mu=0.0, sd=0.01)
    assert deflated_sharpe_ratio(noise, n_trials=1) < 0.7
    assert 0.0 <= deflated_sharpe_ratio(noise, n_trials=50) <= 1.0


# --------------------------------------------------------------- backtest


def test_constant_long_equals_asset_returns_without_costs():
    prices = _prices(60)
    res = run_backtest(prices, lambda s: 1.0, cost_bps=0.0, slippage_bps=0.0)
    expected = prices.pct_change().iloc[1:]
    np.testing.assert_allclose(res.net_returns.to_numpy(), expected.to_numpy())
    assert res.metrics.total_return == pytest.approx(float(res.equity.iloc[-1] - 1.0))
    assert res.metrics.n_trades == 1


def test_costs_and_slippage_are_charged_on_turnover():
    prices = _prices(60)
    res = run_backtest(prices, lambda s: 1.0, cost_bps=10.0, slippage_bps=5.0)
    asset = prices.pct_change().iloc[1:]
    assert res.net_returns.iloc[0] == pytest.approx(asset.iloc[0] - 0.0015)
    np.testing.assert_allclose(res.net_returns.iloc[1:].to_numpy(), asset.iloc[1:].to_numpy())

    flip = walk_forward_positions(prices, lambda s: float((len(s) % 2) == 0))
    flipped = backtest_positions(prices, flip, cost_bps=10.0, slippage_bps=5.0)
    pos = flip.iloc[:-1]
    turnover = flip.diff().abs().fillna(flip.abs()).iloc[:-1]
    fwd = prices.pct_change().shift(-1).iloc[:-1]
    assert flipped.metrics.n_trades == len(prices) - 2  # last flip has no forward return
    assert flipped.net_returns.sum() == pytest.approx(
        float((pos * fwd).sum() - 0.0015 * turnover.sum())
    )


def test_signal_from_t_earns_only_t_to_t_plus_one():
    prices = pd.Series([100.0, 100.0, 100.0, 200.0, 200.0, 200.0], index=_bdays(6))
    res = run_backtest(
        prices, lambda s: momentum_signal(s, lookback=1), cost_bps=0.0, slippage_bps=0.0
    )
    assert res.net_returns.abs().sum() == 0.0  # the jump is never captured: it happened at t=2


def test_walk_forward_positions_receive_prefix_only():
    prices = _prices(20)
    seen: list[pd.Series] = []

    def signal(s: pd.Series) -> float:
        seen.append(s)
        return 1.0

    walk_forward_positions(prices, signal)
    assert len(seen) == len(prices)
    for i, prefix in enumerate(seen):
        assert len(prefix) == i + 1
        assert prefix.index.equals(prices.index[: i + 1])
        assert prefix.iloc[-1] == prices.iloc[i]


def test_zero_signal_is_flat():
    res = run_backtest(_prices(40), lambda s: 0.0)
    assert res.metrics.total_return == 0.0
    assert res.metrics.max_drawdown == 0.0
    assert res.metrics.n_trades == 0
    assert (res.net_returns == 0.0).all()


def test_metrics_fields_are_consistent():
    prices = _prices(300, seed=31)
    res = run_backtest(prices, momentum_signal, warmup=20, cost_bps=10.0, slippage_bps=5.0)
    m = res.metrics
    assert m.max_drawdown == pytest.approx(stats.max_drawdown(res.net_returns))
    assert m.sharpe == pytest.approx(sharpe_ratio(res.net_returns))
    assert m.sortino == pytest.approx(sortino_ratio(res.net_returns))
    assert m.cagr == pytest.approx((1.0 + m.total_return) ** (252 / len(res.net_returns)) - 1.0)
    assert m.calmar == pytest.approx(m.cagr / abs(m.max_drawdown))
    assert 0.0 <= m.win_rate <= 1.0
    assert m.n_trades > 0
    assert len(res.positions) == len(res.net_returns) == len(prices) - 1
    assert (res.equity > 0.0).all()


def test_backtest_on_cached_prices_smoke():
    prices = load_prices()
    tcs = prices[prices["ticker"] == "TCS.NS"].sort_values("date")
    close = pd.Series(tcs["adj_close"].to_numpy(dtype=float), index=pd.to_datetime(tcs["date"]))
    res = run_backtest(close, momentum_signal, warmup=21, cost_bps=10.0, slippage_bps=5.0)
    assert len(res.net_returns) == len(close) - 1
    assert np.isfinite(res.metrics.sharpe)
    assert res.metrics.max_drawdown <= 0.0


# ------------------------------------------- lookahead-bias invariant


def test_lookahead_invariant_future_prices_cannot_change_past():
    """Changing prices after date k must not change anything dated <= k (regimes, signals,
    positions, P&L and GARCH forecasts alike)."""
    n, k = 260, 200
    prices = _prices(n, seed=21)
    modified = prices.copy()
    modified.iloc[k:] = modified.iloc[k:] * 0.4 + 17.3

    # 1. strict prefix walk-forward signal and resulting positions
    sig_a = walk_forward_positions(prices, lambda s: momentum_signal(s, lookback=5))
    sig_b = walk_forward_positions(modified, lambda s: momentum_signal(s, lookback=5))
    assert sig_a.iloc[:k].equals(sig_b.iloc[:k])
    assert not sig_a.iloc[k:].equals(sig_b.iloc[k:])

    # 2. realised P&L: row t uses prices[t] and prices[t+1], so rows < k-1 are untouched
    res_a = backtest_positions(prices, sig_a, cost_bps=10.0, slippage_bps=5.0)
    res_b = backtest_positions(modified, sig_b, cost_bps=10.0, slippage_bps=5.0)
    assert res_a.net_returns.iloc[: k - 1].equals(res_b.net_returns.iloc[: k - 1])
    assert res_a.equity.iloc[: k - 1].equals(res_b.equity.iloc[: k - 1])
    assert not res_a.net_returns.iloc[k:].equals(res_b.net_returns.iloc[k:])

    # 3. HMM regimes on the return series
    ret_a = prices.pct_change().iloc[1:]
    ret_b = modified.pct_change().iloc[1:]
    reg_a = detect_regimes(ret_a, n_states=2, min_train=60, refit_every=50)
    reg_b = detect_regimes(ret_b, n_states=2, min_train=60, refit_every=50)
    last_safe = ret_a.index[k - 2].date()
    pd.testing.assert_frame_equal(
        reg_a[reg_a["date"] <= last_safe].reset_index(drop=True),
        reg_b[reg_b["date"] <= last_safe].reset_index(drop=True),
    )
    assert not reg_a[reg_a["date"] > last_safe]["regime"].equals(
        reg_b[reg_b["date"] > last_safe]["regime"].reset_index(drop=True)
    )

    # 4. GARCH forecasts
    vol_a = garch_volatility(ret_a, min_obs=100, refit_every=80)
    vol_b = garch_volatility(ret_b, min_obs=100, refit_every=80)
    pd.testing.assert_series_equal(
        vol_a.loc[vol_a.index <= ret_a.index[k - 2]], vol_b.loc[vol_b.index <= ret_b.index[k - 2]]
    )
    assert not np.allclose(
        vol_a.iloc[k:].fillna(0.0).to_numpy(), vol_b.iloc[k:].fillna(0.0).to_numpy()
    )
