"""Heavy-duty performance and econometric statistics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps
from statsmodels.api import OLS
from statsmodels.tsa.stattools import adfuller, coint

from shastralab.config import SEED

PERIODS_PER_YEAR = 252
EULER_MASCHERONI = 0.5772156649015329


def sharpe_ratio(
    returns: pd.Series | np.ndarray,
    periods_per_year: int = PERIODS_PER_YEAR,
    risk_free: float = 0.0,
) -> float:
    r = np.asarray(returns, dtype=float)
    excess = r - risk_free / periods_per_year
    sd = float(excess.std(ddof=1)) if excess.size > 1 else 0.0
    if sd <= 0.0:
        return 0.0
    return float(excess.mean() / sd * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series | np.ndarray,
    mar: float = 0.0,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> float:
    """Annualised mean excess return over MAR divided by the downside deviation."""
    r = np.asarray(returns, dtype=float)
    downside = np.minimum(r - mar, 0.0)
    dd = float(np.sqrt(np.mean(downside**2)))
    if dd <= 0.0:
        return 0.0
    return float((r.mean() - mar) / dd * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series | np.ndarray) -> float:
    """Deepest peak-to-trough decline of the compounded equity curve (<= 0)."""
    r = np.asarray(returns, dtype=float)
    if r.size == 0:
        return 0.0
    equity = np.concatenate(([1.0], np.cumprod(1.0 + r)))
    drawdowns = equity / np.maximum.accumulate(equity) - 1.0
    return float(drawdowns.min())


def historical_var(returns: pd.Series | np.ndarray, alpha: float = 0.05) -> float:
    return float(np.quantile(np.asarray(returns, dtype=float), alpha))


def historical_cvar(returns: pd.Series | np.ndarray, alpha: float = 0.05) -> float:
    """Mean return in the worst `alpha` tail."""
    r = np.asarray(returns, dtype=float)
    return float(r[r <= np.quantile(r, alpha)].mean())


def cornish_fisher_var(returns: pd.Series | np.ndarray, alpha: float = 0.05) -> float:
    """Modified VaR via the Cornish-Fisher expansion with skewness and excess kurtosis."""
    r = np.asarray(returns, dtype=float)
    z = float(sps.norm.ppf(alpha))
    skew = float(sps.skew(r))
    exkurt = float(sps.kurtosis(r))
    z_cf = (
        z
        + (z**2 - 1.0) * skew / 6.0
        + (z**3 - 3.0 * z) * exkurt / 24.0
        - (2.0 * z**3 - 5.0 * z) * skew**2 / 36.0
    )
    return float(r.mean() + r.std(ddof=1) * z_cf)


def cornish_fisher_cvar(returns: pd.Series | np.ndarray, alpha: float = 0.05) -> float:
    """Cornish-Fisher CVaR: average of the modified quantile over u in (0, alpha]."""
    r = np.asarray(returns, dtype=float)
    u = np.linspace(alpha / 2000.0, alpha, 2000)
    z = sps.norm.ppf(u)
    skew = float(sps.skew(r))
    exkurt = float(sps.kurtosis(r))
    z_cf = (
        z
        + (z**2 - 1.0) * skew / 6.0
        + (z**3 - 3.0 * z) * exkurt / 24.0
        - (2.0 * z**3 - 5.0 * z) * skew**2 / 36.0
    )
    return float(np.mean(r.mean() + r.std(ddof=1) * z_cf))


def _bootstrap_indices(rng: np.random.Generator, n: int, p: float) -> np.ndarray:
    """One stationary-bootstrap index path (Politis & Romano 1994)."""
    idx = np.empty(n, dtype=int)
    i = int(rng.integers(n))
    for t in range(n):
        if t and rng.random() < p:
            i = int(rng.integers(n))
        idx[t] = i
        i = (i + 1) % n
    return idx


def stationary_bootstrap_sharpe_ci(
    returns: pd.Series | np.ndarray,
    n_boot: int = 1000,
    mean_block: float = 10.0,
    alpha: float = 0.05,
    seed: int = SEED,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> tuple[float, float]:
    """Stationary-bootstrap (geometric block lengths, mean `mean_block`) CI for the Sharpe ratio."""
    r = np.asarray(returns, dtype=float)
    n = len(r)
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    draws = np.empty(n_boot)
    for b in range(n_boot):
        draws[b] = sharpe_ratio(r[_bootstrap_indices(rng, n, p)], periods_per_year)
    lo, hi = np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def deflated_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    n_trials: int = 1,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio: P(true SR > 0 | n_trials searched).

    Uses the per-period Sharpe and its skew/kurtosis-adjusted standard error; the expected
    maximum Sharpe under the null across `n_trials` independent trials is subtracted.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    sd = float(r.std(ddof=1))
    if n < 3 or sd <= 0.0:
        return 0.0
    sr = float(r.mean() / sd)
    skew = float(sps.skew(r))
    kurt = float(sps.kurtosis(r, fisher=False))
    denom = float(np.sqrt(max(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2, 1e-12)))
    se = denom / float(np.sqrt(n - 1))
    sr0 = 0.0
    if n_trials > 1:
        z1 = float(sps.norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(sps.norm.ppf(1.0 - 1.0 / (n_trials * np.e)))
        sr0 = se * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)
    return float(sps.norm.cdf((sr - sr0) / se))


def newey_west_tstat(x: pd.Series | np.ndarray, lags: int | None = None) -> float:
    """HAC (Newey-West) t-statistic of the sample mean of x; default lags = NW rule of thumb."""
    r = np.asarray(x, dtype=float)
    n = len(r)
    if lags is None:
        lags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    res = OLS(r, np.ones((n, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(res.tvalues[0])


@dataclass(frozen=True)
class ADFResult:
    stat: float
    pvalue: float
    lags: int
    stationary: bool


def adf_test(series: pd.Series | np.ndarray, significance: float = 0.05) -> ADFResult:
    """Augmented Dickey-Fuller test; H0 = unit root (non-stationary)."""
    out = adfuller(np.asarray(series, dtype=float), autolag="AIC", result_object=False)
    stat, pvalue, lags = float(out[0]), float(out[1]), int(out[2])
    return ADFResult(stat, pvalue, lags, pvalue < significance)


def half_life(spread: pd.Series | np.ndarray) -> float:
    """Half-life of mean reversion from an AR(1) fit on the spread."""
    s = np.asarray(spread, dtype=float)
    b = float(np.polyfit(s[:-1], np.diff(s), 1)[0])
    if not -1.0 < b < 0.0:
        return float("inf")
    return float(-np.log(2.0) / np.log(1.0 + b))


@dataclass(frozen=True)
class CointegrationResult:
    stat: float
    pvalue: float
    hedge_ratio: float
    half_life: float
    cointegrated: bool
    spread: pd.Series


def cointegration_test(
    y: pd.Series,
    x: pd.Series,
    significance: float = 0.05,
) -> CointegrationResult:
    """Engle-Granger two-step cointegration test of y on x, plus OLS hedge ratio and spread."""
    yv = np.asarray(y, dtype=float)
    xv = np.asarray(x, dtype=float)
    stat, pvalue, _ = coint(yv, xv, autolag="aic")
    slope, intercept = np.polyfit(xv, yv, 1)
    spread = pd.Series(yv - intercept - slope * xv, index=y.index, name="spread")
    return CointegrationResult(
        stat=float(stat),
        pvalue=float(pvalue),
        hedge_ratio=float(slope),
        half_life=half_life(spread),
        cointegrated=bool(pvalue < significance),
        spread=spread,
    )
