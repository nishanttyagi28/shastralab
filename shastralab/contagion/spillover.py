"""Diebold-Yilmaz generalized-FEVD spillover on information-clock returns."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from shastralab.contagion import align
from shastralab.pit.snapshot import Snapshot


def fit_var(
    returns: pd.DataFrame, lags: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS VAR(p) -> (coefs (p, n, n), intercept (n,), residual sigma (n, n))."""
    if lags < 1:
        raise ValueError("lags must be >= 1")
    frame = returns.dropna(how="any").astype(float)
    n_obs, n_vars = frame.shape
    if n_vars < 2:
        raise ValueError("need at least two assets for spillover")
    if n_obs <= lags + n_vars + 1:
        raise ValueError("not enough observations to fit VAR")
    data = frame.to_numpy(dtype=float)
    rows = n_obs - lags
    y = data[lags:, :]
    design_cols = [np.ones((rows, 1))]
    for lag in range(1, lags + 1):
        design_cols.append(data[lags - lag : n_obs - lag, :])
    x = np.hstack(design_cols)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    residuals = y - x @ beta
    dof = max(1, rows - x.shape[1])
    sigma = residuals.T @ residuals / dof
    sigma = 0.5 * (sigma + sigma.T)
    diag = np.diag(sigma)
    eps = max(float(np.mean(np.maximum(diag, 0.0))) * 1e-12, 1e-18)
    sigma = sigma + eps * np.eye(n_vars)
    coefs = np.empty((lags, n_vars, n_vars), dtype=float)
    for k in range(lags):
        block = beta[1 + k * n_vars : 1 + (k + 1) * n_vars, :]
        coefs[k] = block.T
    return coefs, beta[0, :].copy(), sigma


def ma_coefficients(var_coefs: np.ndarray, horizon: int) -> np.ndarray:
    """MA coefficient matrices A_0 ... A_{H-1} of a VAR(p)."""
    coefs = np.asarray(var_coefs, dtype=float)
    if coefs.ndim == 2:
        coefs = coefs[None, :, :]
    if coefs.ndim != 3 or coefs.shape[1] != coefs.shape[2]:
        raise ValueError("var_coefs must be (p, n, n)")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    p, n, _ = coefs.shape
    ma = np.zeros((horizon, n, n), dtype=float)
    ma[0] = np.eye(n)
    for h in range(1, horizon):
        acc = np.zeros((n, n), dtype=float)
        for k in range(1, min(h, p) + 1):
            acc += coefs[k - 1] @ ma[h - k]
        ma[h] = acc
    return ma


def gfevd(var_coefs: np.ndarray, sigma: np.ndarray, horizon: int = 10) -> np.ndarray:
    """Row-normalised generalized forecast error variance decomposition."""
    cov = np.asarray(sigma, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("sigma must be square")
    n = cov.shape[0]
    cov = 0.5 * (cov + cov.T)
    coefs = np.asarray(var_coefs, dtype=float)
    if coefs.ndim == 2:
        coefs = coefs[None, :, :]
    if coefs.shape[1:] != (n, n):
        raise ValueError("var_coefs shape does not match sigma")
    ma = ma_coefficients(coefs, horizon)
    b = ma @ cov
    numerator = np.sum(b * b, axis=0) / np.maximum(np.diag(cov), 1e-18)[None, :]
    denom = np.einsum("hij,jk,hik->i", ma, cov, ma)
    denom = np.maximum(denom, 1e-18)
    theta = numerator / denom[:, None]
    totals = theta.sum(axis=1, keepdims=True)
    totals = np.where(totals > 0.0, totals, 1.0)
    return theta / totals


def total_spillover(theta_norm: np.ndarray) -> float:
    """Total spillover index S = 100 * sum_{i != j} theta_ij / N."""
    n = theta_norm.shape[0]
    if n < 2:
        return 0.0
    off = float(theta_norm.sum() - np.trace(theta_norm))
    return 100.0 * off / n


def directional_spillover(
    theta_norm: np.ndarray, tickers: Sequence[str]
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """TO i (from others), FROM i (to others) and NET = FROM - TO, in percent."""
    to: dict[str, float] = {}
    frm: dict[str, float] = {}
    net: dict[str, float] = {}
    for i, ticker in enumerate(tickers):
        to_i = 100.0 * float(theta_norm[i, :].sum() - theta_norm[i, i])
        from_i = 100.0 * float(theta_norm[:, i].sum() - theta_norm[i, i])
        to[str(ticker)] = to_i
        frm[str(ticker)] = from_i
        net[str(ticker)] = from_i - to_i
    return to, frm, net


def dy_from_returns(returns: pd.DataFrame, lags: int = 2, horizon: int = 10) -> np.ndarray:
    """Normalised GFEVD from a returns frame (columns are assets)."""
    coefs, _intercept, sigma = fit_var(returns, lags=lags)
    return gfevd(coefs, sigma, horizon=horizon)


def dy_indices(
    returns: pd.DataFrame, tickers: Sequence[str], lags: int = 2, horizon: int = 10
) -> tuple[float, dict[str, float], dict[str, float], dict[str, float]]:
    """Total and directional spillover indices for one window."""
    theta = dy_from_returns(returns, lags=lags, horizon=horizon)
    to, frm, net = directional_spillover(theta, tickers)
    return total_spillover(theta), to, frm, net


def rolling_dy(
    snap: Snapshot,
    tickers: Sequence[str],
    window: int = 120,
    lags: int = 2,
) -> pd.DataFrame:
    """Rolling DY spillover indices on information-clock returns.

    columns: total, to_<ticker>, from_<ticker>, net_<ticker>; index: close_utc
    """
    names = [str(t) for t in tickers]
    frame = align.info_clock_returns(snap, names)
    columns = ["total"]
    for ticker in names:
        columns.extend([f"to_{ticker}", f"from_{ticker}", f"net_{ticker}"])
    if frame.empty or len(frame) < window:
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], name="close_utc"))
    rows: list[dict[str, float]] = []
    stamps: list[pd.Timestamp] = []
    for end in range(window, len(frame) + 1):
        sample = frame.iloc[end - window : end].dropna(how="any")
        if len(sample) <= lags + len(names) + 1:
            continue
        try:
            total, to, frm, net = dy_indices(sample, names, lags=lags, horizon=10)
        except (ValueError, np.linalg.LinAlgError):
            continue
        row: dict[str, float] = {"total": total}
        for ticker in names:
            row[f"to_{ticker}"] = to[ticker]
            row[f"from_{ticker}"] = frm[ticker]
            row[f"net_{ticker}"] = net[ticker]
        rows.append(row)
        stamps.append(pd.Timestamp(frame.index[end - 1]))
    if not rows:
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], name="close_utc"))
    out = pd.DataFrame(rows, index=pd.DatetimeIndex(stamps, name="close_utc"))
    return out[columns]
