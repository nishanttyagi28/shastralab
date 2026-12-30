from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

import shastralab.data.market as market
from shastralab.config import TICKERS
from shastralab.data.market import COLUMNS, dollar_volume, fetch_prices, synthetic_prices
from shastralab.quant.cross_asset import align_returns, rolling_correlation
from shastralab.quant.stats import sharpe_ratio
from shastralab.quant.volatility import (
    garch_volatility,
    garch_volatility_panel,
    realized_volatility,
)


def _fake_download_frame(dates: list[date], close: float = 100.0) -> pd.DataFrame:
    n = len(dates)
    index = pd.DatetimeIndex(pd.to_datetime(dates), name="Date")
    return pd.DataFrame(
        {
            "Open": [close] * n,
            "High": [close * 1.01] * n,
            "Low": [close * 0.99] * n,
            "Close": [close] * n,
            "Adj Close": [close] * n,
            "Volume": [1_000_000.0] * n,
        },
        index=index,
    )


def test_annualization_scales_with_periods_per_year() -> None:
    rng = np.random.default_rng(4)
    r = pd.Series(rng.normal(0.0002, 0.011, 240), index=pd.bdate_range("2024-01-01", periods=240))
    rv252 = realized_volatility(r, window=21, periods_per_year=252)
    rv365 = realized_volatility(r, window=21, periods_per_year=365)
    np.testing.assert_allclose(
        (rv365 / rv252).dropna().to_numpy(), np.sqrt(365.0 / 252.0), rtol=0.0, atol=1e-9
    )

    g252 = garch_volatility(r, min_obs=100, refit_every=200, periods_per_year=252)
    g365 = garch_volatility(r, min_obs=100, refit_every=200, periods_per_year=365)
    valid = g252.notna()
    np.testing.assert_allclose(
        (g365[valid] / g252[valid]).to_numpy(), np.sqrt(365.0 / 252.0), rtol=0.0, atol=1e-9
    )


def test_garch_panel_uses_crypto_annualization(mixed_prices: pd.DataFrame) -> None:
    panel = garch_volatility_panel(mixed_prices, min_obs=100, refit_every=500)
    btc = panel[panel["ticker"] == "BTC-USD"].sort_values("date")
    g = mixed_prices[mixed_prices["ticker"] == "BTC-USD"].sort_values("date")
    close = pd.Series(g["adj_close"].to_numpy(dtype=float), index=pd.to_datetime(g["date"]))
    returns = close.pct_change().iloc[1:]
    expected = garch_volatility(
        returns, min_obs=100, refit_every=500, periods_per_year=365
    ).dropna()
    assert len(btc) == len(expected)
    np.testing.assert_allclose(
        btc["sigma_annual"].to_numpy(dtype=float), expected.to_numpy(), rtol=1e-12
    )
    wrong = garch_volatility(
        returns, min_obs=100, refit_every=500, periods_per_year=252
    ).dropna()
    assert not np.allclose(btc["sigma_annual"].to_numpy(dtype=float), wrong.to_numpy())


def test_fetch_prices_ttl_cache_and_force(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    cache = tmp_path / "prices.parquet"
    monkeypatch.setattr(market, "PRICES_PATH", cache)
    calls: list[str] = []
    end = datetime.now(UTC).date() - timedelta(days=10)

    def fake_download(ticker: str, *args: object, **kwargs: object) -> pd.DataFrame:
        calls.append(ticker)
        dates = list(pd.bdate_range(end=end, periods=5).date)
        return _fake_download_frame(dates)

    monkeypatch.setattr(market.yf, "download", fake_download)

    first = fetch_prices(["AAPL"], ttl_hours=20.0)
    assert len(calls) == 1
    assert list(first.columns) == COLUMNS
    assert cache.exists()

    second = fetch_prices(["AAPL"], ttl_hours=20.0)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(first, second)

    fetch_prices(["AAPL"], ttl_hours=20.0, force=True)
    assert len(calls) == 2

    before = len(calls)
    fetch_prices(["AAPL", "BTC-USD"], ttl_hours=20.0)
    assert set(calls[before:]) == {"AAPL", "BTC-USD"}


def test_fetch_prices_drops_partial_bar(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    cache = tmp_path / "prices.parquet"
    monkeypatch.setattr(market, "PRICES_PATH", cache)
    today = datetime.now(UTC).date()
    dates = [today - timedelta(days=2), today - timedelta(days=1), today]

    def fake_download(ticker: str, *args: object, **kwargs: object) -> pd.DataFrame:
        return _fake_download_frame(dates)

    monkeypatch.setattr(market.yf, "download", fake_download)
    result = fetch_prices(["AAPL"], force=True)
    assert today not in set(result["date"])
    assert set(result["date"]) == {dates[0], dates[1]}


def test_dollar_volume_units(mixed_prices: pd.DataFrame) -> None:
    dv = dollar_volume(mixed_prices)
    assert dv.index.equals(mixed_prices.index)
    equity = mixed_prices["ticker"].isin(["AAPL", "TCS.NS"])
    crypto = mixed_prices["ticker"] == "BTC-USD"
    np.testing.assert_allclose(
        dv[equity].to_numpy(),
        (mixed_prices.loc[equity, "volume"] * mixed_prices.loc[equity, "close"]).to_numpy(),
    )
    np.testing.assert_allclose(
        dv[crypto].to_numpy(), mixed_prices.loc[crypto, "volume"].to_numpy(dtype=float)
    )


def test_align_returns_daily_joint_calendar(mixed_prices: pd.DataFrame) -> None:
    returns = align_returns(mixed_prices, "D")
    frame = mixed_prices.assign(date=pd.to_datetime(mixed_prices["date"]))
    wide = frame.pivot_table(index="date", columns="ticker", values="adj_close", aggfunc="last")
    common = wide.dropna(how="any").sort_index()
    assert list(returns.index) == list(common.index[1:])
    assert (returns.index.day_of_week < 5).all()
    np.testing.assert_allclose(
        returns["BTC-USD"].sum(),
        np.log(common["BTC-USD"].iloc[-1] / common["BTC-USD"].iloc[0]),
    )


def test_rolling_correlation_no_lookahead(mixed_prices: pd.DataFrame) -> None:
    returns = align_returns(mixed_prices, "W-FRI")
    window = 20
    base = rolling_correlation(returns, window)
    assert list(base.columns) == ["date", "ticker_a", "ticker_b", "corr"]
    assert (base["ticker_a"] < base["ticker_b"]).all()
    assert base["corr"].notna().all()

    cut = returns.index[len(returns) // 2]
    rng = np.random.default_rng(7)
    perturbed = returns.copy()
    after = perturbed.index > cut
    perturbed.loc[after] = rng.normal(0.0, 0.05, (int(after.sum()), perturbed.shape[1]))
    alt = rolling_correlation(perturbed, window)
    left = base[base["date"] <= cut].reset_index(drop=True)
    right = alt[alt["date"] <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)
    changed = base[base["date"] > cut].reset_index(drop=True)
    alt_changed = alt[alt["date"] > cut].reset_index(drop=True)
    assert not changed["corr"].equals(alt_changed["corr"])


def test_legacy_defaults_and_crypto_calendar_fixture() -> None:
    r = pd.Series([0.01, -0.005, 0.02, 0.003])
    assert sharpe_ratio(r) == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))

    prices = synthetic_prices(seed=7)
    assert list(prices.columns) == COLUMNS
    assert set(prices["ticker"]) == set(TICKERS)
    assert len(prices) == 260 * len(TICKERS)

    mixed = synthetic_prices(seed=1, n_days=30, tickers=["AAPL", "BTC-USD"])
    btc_dates = mixed[mixed["ticker"] == "BTC-USD"]["date"]
    aapl_dates = mixed[mixed["ticker"] == "AAPL"]["date"]
    assert len(btc_dates) == len(aapl_dates) == 30
    assert any(d.weekday() >= 5 for d in btc_dates)
    assert all(d.weekday() < 5 for d in aapl_dates)
