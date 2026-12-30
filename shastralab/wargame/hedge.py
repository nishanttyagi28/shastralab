"""Rockafellar-Uryasev CVaR hedge LP and Black-Scholes put proxy."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 0.0
    p, denom = k / n, 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * float(np.sqrt(max(p * (1.0 - p) / n + z * z / (4.0 * n * n), 0.0))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def cvar_loss(pnl: np.ndarray, alpha: float = 0.95) -> float:
    """Expected worst-tail loss (positive number when the tail loses money)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    values = np.asarray(pnl, dtype=float).ravel()
    if values.size == 0:
        raise ValueError("pnl must be non-empty")
    k = max(1, int(np.ceil((1.0 - alpha) * values.size)))
    worst = np.sort(values)[:k]
    return float(-worst.mean())


def var_loss(pnl: np.ndarray, alpha: float = 0.95) -> float:
    """Historical VaR as a positive loss number."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    values = np.asarray(pnl, dtype=float).ravel()
    if values.size == 0:
        raise ValueError("pnl must be non-empty")
    return float(-np.quantile(values, 1.0 - alpha))


def cvar_hedge(
    book_pnl: np.ndarray,
    hedge_pnl: np.ndarray,
    cost: np.ndarray,
    budget: float,
    bounds: tuple[float, float],
    alpha: float = 0.95,
) -> np.ndarray:
    """Minimise CVaR(book + hedge) subject to cost @ |h| <= budget and h bounds."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    book = np.asarray(book_pnl, dtype=float).ravel()
    hedges = np.asarray(hedge_pnl, dtype=float)
    if hedges.ndim == 1:
        hedges = hedges.reshape(-1, 1)
    if hedges.ndim != 2 or hedges.shape[0] != book.size:
        raise ValueError("hedge_pnl must have shape (n_scenarios, n_instruments)")
    n_scen, n_inst = hedges.shape
    costs = np.asarray(cost, dtype=float).ravel()
    if costs.size != n_inst:
        raise ValueError("cost must have one entry per hedge instrument")
    if budget < 0.0:
        raise ValueError("budget must be non-negative")
    lo, hi = float(bounds[0]), float(bounds[1])
    if lo > hi:
        raise ValueError("bounds must be ordered")
    c = np.concatenate(
        [
            np.zeros(2 * n_inst),
            np.ones(1),
            np.full(n_scen, 1.0 / ((1.0 - alpha) * n_scen)),
        ]
    )
    a_ub, b_ub = _constraints(book, hedges, np.maximum(costs, 0.0), budget, lo, hi)
    bounds_list = (
        [(0.0, None)] * (2 * n_inst)
        + [(None, None)]
        + [(0.0, None)] * n_scen
    )
    result = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds_list, method="highs")
    if not result.success:
        raise RuntimeError(f"CVaR hedge LP failed: {result.message}")
    weights = result.x[:n_inst] - result.x[n_inst : 2 * n_inst]
    return np.clip(weights, lo, hi)


def _constraints(
    book: np.ndarray,
    hedges: np.ndarray,
    costs: np.ndarray,
    budget: float,
    lo: float,
    hi: float,
) -> tuple[np.ndarray, np.ndarray]:
    n_scen, n_inst = hedges.shape
    n_vars = 2 * n_inst + 1 + n_scen
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    # u_j >= -(book_j + H_j h) - alpha  <=>  -H_j h - alpha - u_j <= book_j
    for j in range(n_scen):
        row = np.zeros(n_vars)
        row[0:n_inst] = -hedges[j]
        row[n_inst : 2 * n_inst] = hedges[j]
        row[2 * n_inst] = -1.0
        row[2 * n_inst + 1 + j] = -1.0
        rows.append(row)
        rhs.append(float(book[j]))
    budget_row = np.zeros(n_vars)
    budget_row[0:n_inst] = costs
    budget_row[n_inst : 2 * n_inst] = costs
    rows.append(budget_row)
    rhs.append(float(budget))
    upper_row = np.zeros(n_vars)
    upper_row[0:n_inst] = 1.0
    upper_row[n_inst : 2 * n_inst] = -1.0
    rows.append(upper_row)
    rhs.append(hi)
    lower_row = np.zeros(n_vars)
    lower_row[0:n_inst] = -1.0
    lower_row[n_inst : 2 * n_inst] = 1.0
    rows.append(lower_row)
    rhs.append(-lo)
    return np.vstack(rows), np.asarray(rhs, dtype=float)


def bs_put_price(
    spot: float, strike: float, rate: float, vol: float, maturity: float
) -> float:
    """Black-Scholes European put price; proxy-priced when vol comes from VIX."""
    if spot <= 0.0 or strike <= 0.0 or maturity <= 0.0:
        raise ValueError("spot, strike and maturity must be positive")
    if vol <= 0.0:
        return max(strike * np.exp(-rate * maturity) - spot, 0.0)
    sqrt_t = np.sqrt(maturity)
    d1 = (np.log(spot / strike) + (rate + 0.5 * vol * vol) * maturity) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    return float(
        strike * np.exp(-rate * maturity) * norm.cdf(-d2) - spot * norm.cdf(-d1)
    )


def put_payoff(spot: float, strike: float) -> float:
    """Intrinsic value of a long put at expiry."""
    return float(max(strike - spot, 0.0))
