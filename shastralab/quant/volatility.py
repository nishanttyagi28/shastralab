"""GARCH(1,1) conditional volatility forecasts made strictly with data up to each date."""

from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model

from shastralab import config

PERIODS_PER_YEAR = 252


def realized_volatility(
    returns: pd.Series, window: int = 21, periods_per_year: int = PERIODS_PER_YEAR
) -> pd.Series:
    """Annualised rolling standard deviation of returns."""
    return returns.rolling(window).std(ddof=1) * np.sqrt(periods_per_year)


def _fit_garch(r: np.ndarray) -> tuple[float, float, float, float]:
    """GARCH(1,1) (mu, omega, alpha, beta) in decimal-return units, fitted on r."""
    res = arch_model(r * 100.0, mean="constant", vol="garch", p=1, q=1, dist="normal").fit(
        disp="off"
    )
    p = res.params
    return (
        float(p["mu"]) / 100.0,
        float(p["omega"]) / 1e4,
        float(p["alpha[1]"]),
        float(p["beta[1]"]),
    )


def _filter_variance(
    eps: np.ndarray, omega: float, alpha: float, beta: float, init: float
) -> np.ndarray:
    """sigma2[t] = Var(eps[t] | eps[:t]) for t = 0..n-1."""
    sigma2 = np.empty(len(eps))
    sigma2[0] = init
    for t in range(1, len(eps)):
        sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
    return sigma2


def _horizon_variance(v1: float, omega: float, alpha: float, beta: float, horizon: int) -> float:
    """Sum of the next `horizon` daily forecast variances, given the 1-step-ahead variance v1."""
    total = 0.0
    v = v1
    for _ in range(horizon):
        total += v
        v = omega + (alpha + beta) * v
    return total


def garch_volatility(
    returns: pd.Series,
    horizon: int = 1,
    min_obs: int = 250,
    refit_every: int = 21,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> pd.Series:
    """Annualised GARCH(1,1) forecast at t for the next `horizon` days, using returns up to t only.

    Refits every `refit_every` dates on an expanding window; between refits the parameters are
    frozen and the conditional variance recursion is updated with the observed returns.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n <= min_obs:
        raise ValueError(f"need more than {min_obs} returns, got {n}")
    out = np.full(n, np.nan)
    last_fit = -(10**9)
    mu = omega = alpha = beta = 0.0
    sigma2 = np.zeros(0)
    for t in range(min_obs, n):
        if t - last_fit >= refit_every:
            mu, omega, alpha, beta = _fit_garch(r[: t + 1])
            eps = r[: t + 1] - mu
            sigma2 = _filter_variance(eps, omega, alpha, beta, init=float(eps.var()))
            last_fit = t
        else:
            sigma2 = np.append(sigma2, omega + alpha * (r[t - 1] - mu) ** 2 + beta * sigma2[-1])
        v1 = omega + alpha * (r[t] - mu) ** 2 + beta * sigma2[t]
        total = _horizon_variance(v1, omega, alpha, beta, horizon)
        out[t] = np.sqrt(total / horizon * periods_per_year)
    return pd.Series(out, index=returns.index, name="sigma_annual")


def garch_volatility_panel(
    prices: pd.DataFrame,
    horizon: int = 1,
    min_obs: int = 250,
    refit_every: int = 21,
) -> pd.DataFrame:
    """Long-format prices (date, ticker, adj_close) -> date, ticker, sigma_annual, horizon_days."""
    frames: list[pd.DataFrame] = []
    for ticker, g in prices.groupby("ticker", sort=True):
        g = g.sort_values("date")
        close = pd.Series(g["adj_close"].to_numpy(dtype=float), index=pd.to_datetime(g["date"]))
        periods = config.periods_per_year(str(ticker))
        series = garch_volatility(
            close.pct_change().iloc[1:], horizon, min_obs, refit_every, periods
        )
        frames.append(
            pd.DataFrame(
                {
                    "date": series.dropna().index.date,
                    "ticker": ticker,
                    "sigma_annual": series.dropna().to_numpy(),
                    "horizon_days": horizon,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
