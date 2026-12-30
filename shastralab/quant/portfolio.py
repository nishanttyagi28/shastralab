"""Long-only portfolio allocators and walk-forward portfolio backtesting."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

from shastralab.config import TRANSACTION_COST_BPS
from shastralab.quant import stats
from shastralab.quant.backtest import (
    PERIODS_PER_YEAR,
    SLIPPAGE_BPS,
    VOLUME_ADV_WINDOW,
    CostModel,
)
from shastralab.schemas import BacktestMetrics

WEIGHT_FLOOR = 1e-12


@dataclass(frozen=True)
class PortfolioBacktestResult:
    weights: pd.DataFrame
    net_returns: pd.Series
    equity: pd.Series
    metrics: BacktestMetrics


def _clean_returns(returns: pd.DataFrame) -> pd.DataFrame:
    frame = returns.astype(float)
    frame = frame.loc[:, frame.notna().any(axis=0)]
    if frame.shape[1] == 0:
        raise ValueError("returns must contain at least one asset")
    return frame.fillna(0.0)


def _normalise_weights(weights: np.ndarray, columns: pd.Index) -> pd.Series:
    w = np.maximum(np.asarray(weights, dtype=float), 0.0)
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0.0:
        w = np.full(len(columns), 1.0 / len(columns))
    else:
        w = w / total
    return pd.Series(w, index=columns, name="weight")


def equal_weight(returns: pd.DataFrame) -> pd.Series:
    frame = _clean_returns(returns)
    n = frame.shape[1]
    return pd.Series(1.0 / n, index=frame.columns, name="weight")


def risk_parity_weights(returns: pd.DataFrame) -> pd.Series:
    """Equal risk contribution weights via SLSQP from an inverse-volatility initial point."""
    frame = _clean_returns(returns)
    n = frame.shape[1]
    if n == 1:
        return _normalise_weights(np.ones(1), frame.columns)
    cov = frame.cov().to_numpy(dtype=float) * PERIODS_PER_YEAR
    vols = np.sqrt(np.maximum(np.diag(cov), 0.0))
    vols = np.where(vols > WEIGHT_FLOOR, vols, 1.0)
    inv_vol = 1.0 / vols
    x0 = inv_vol / inv_vol.sum()
    scale = float(np.mean(np.diag(cov)))
    cov_n = cov / scale if scale > WEIGHT_FLOOR else np.eye(n)

    def objective(w: np.ndarray) -> float:
        rc = w * (cov_n @ w)
        return float(np.sum((rc - rc.mean()) ** 2))

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=({"type": "eq", "fun": lambda w: float(w.sum()) - 1.0},),
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    return _normalise_weights(result.x, frame.columns)


def _cluster_var(cov: np.ndarray, indices: list[int]) -> float:
    sub = cov[np.ix_(indices, indices)]
    inv_var = 1.0 / np.maximum(np.diag(sub), WEIGHT_FLOOR)
    ivp = inv_var / inv_var.sum()
    return float(ivp @ sub @ ivp)


def hrp_weights(returns: pd.DataFrame) -> pd.Series:
    """Hierarchical Risk Parity: single-linkage clustering on correlation distance."""
    frame = _clean_returns(returns)
    n = frame.shape[1]
    if n == 1:
        return _normalise_weights(np.ones(1), frame.columns)
    cov = (frame.cov() * PERIODS_PER_YEAR).to_numpy(dtype=float)
    corr = np.nan_to_num(frame.corr().to_numpy(dtype=float), nan=0.0)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)
    tree = linkage(squareform(dist, checks=False), method="single")
    order = [int(i) for i in leaves_list(tree)]

    def bisect(indices: list[int]) -> dict[int, float]:
        if len(indices) == 1:
            return {indices[0]: 1.0}
        split = len(indices) // 2
        left, right = indices[:split], indices[split:]
        var_left, var_right = _cluster_var(cov, left), _cluster_var(cov, right)
        total = var_left + var_right
        alpha = 1.0 - var_left / total if total > 0.0 else 0.5
        w_left, w_right = bisect(left), bisect(right)
        return {i: alpha * w for i, w in w_left.items()} | {
            i: (1.0 - alpha) * w for i, w in w_right.items()
        }

    allocated = bisect(order)
    raw = np.array([allocated[i] for i in range(n)], dtype=float)
    return _normalise_weights(raw, frame.columns)


def turnover_penalized_weights(
    returns: pd.DataFrame,
    prev_weights: pd.Series | None = None,
    risk_aversion: float = 1.0,
    turnover_penalty: float = 0.005,
) -> pd.Series:
    """Long-only mean-variance weights with an L1/L2 penalty on deviation from prev_weights."""
    frame = _clean_returns(returns)
    columns = frame.columns
    n = frame.shape[1]
    if n == 1:
        return _normalise_weights(np.ones(1), columns)
    mu = frame.mean().to_numpy(dtype=float) * PERIODS_PER_YEAR
    cov = frame.cov().to_numpy(dtype=float) * PERIODS_PER_YEAR
    prev: np.ndarray | None = None
    if prev_weights is not None:
        aligned = np.maximum(
            prev_weights.reindex(columns).fillna(0.0).to_numpy(dtype=float), 0.0
        )
        total = float(aligned.sum())
        prev = aligned / total if total > 0.0 else np.full(n, 1.0 / n)
    x0 = prev.copy() if prev is not None else np.full(n, 1.0 / n)

    def objective(w: np.ndarray) -> float:
        value = 0.5 * risk_aversion * float(w @ cov @ w) - float(w @ mu)
        if prev is not None:
            diff = w - prev
            value += turnover_penalty * (
                float(np.abs(diff).sum()) + float(diff @ diff)
            )
        return value

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=({"type": "eq", "fun": lambda w: float(w.sum()) - 1.0},),
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    return _normalise_weights(result.x, columns)


_ALLOCATORS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "equal": equal_weight,
    "equal_weight": equal_weight,
    "risk_parity": risk_parity_weights,
    "risk_parity_weights": risk_parity_weights,
    "hrp": hrp_weights,
    "hrp_weights": hrp_weights,
    "turnover": turnover_penalized_weights,
    "turnover_penalized": turnover_penalized_weights,
    "turnover_penalized_weights": turnover_penalized_weights,
}


def _to_wide_prices(
    prices_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    columns = set(prices_df.columns)
    if {"date", "ticker"} <= columns and ("adj_close" in columns or "close" in columns):
        price_col = "adj_close" if "adj_close" in columns else "close"
        frame = prices_df.copy()
        frame["date"] = pd.to_datetime(frame["date"])
        wide = frame.pivot_table(
            index="date", columns="ticker", values=price_col, aggfunc="last"
        ).sort_index()
        volume: pd.DataFrame | None = None
        if "volume" in columns:
            volume = frame.pivot_table(
                index="date", columns="ticker", values="volume", aggfunc="last"
            ).sort_index()
        return wide.astype(float), volume.astype(float) if volume is not None else None
    wide = prices_df.astype(float).copy()
    if not isinstance(wide.index, pd.DatetimeIndex):
        wide.index = pd.to_datetime(wide.index)
    return wide.sort_index(), None


def _align_weights(weights: pd.Series, columns: pd.Index) -> np.ndarray:
    series = weights.reindex(columns).fillna(0.0).astype(float).to_numpy()
    return _normalise_weights(series, columns).to_numpy()


def backtest_portfolio(
    prices_df: pd.DataFrame,
    allocator: str | Callable[[pd.DataFrame], pd.Series] = "hrp",
    rebalance_freq: int = 21,
    lookback: int = 63,
    cost_model: CostModel | None = None,
    cost_bps: float = TRANSACTION_COST_BPS,
    slippage_bps: float = SLIPPAGE_BPS,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> PortfolioBacktestResult:
    """Walk-forward multi-asset backtest: rebalance on trailing returns, charge turnover costs."""
    if rebalance_freq <= 0:
        raise ValueError("rebalance_freq must be positive")
    if lookback <= 1:
        raise ValueError("lookback must be greater than 1")
    wide, volume_wide = _to_wide_prices(prices_df)
    if len(wide) < lookback + 2:
        raise ValueError(f"need at least {lookback + 2} price dates, got {len(wide)}")
    model = cost_model or CostModel(cost_bps=cost_bps, slippage_bps=slippage_bps)
    columns = wide.columns
    n_dates, n_assets = len(wide), len(columns)
    returns = wide.pct_change()
    if isinstance(allocator, str):
        name = allocator.lower()
        if name not in _ALLOCATORS:
            raise ValueError(f"unknown allocator {allocator!r}")
        fn = _ALLOCATORS[name]
        penalized = name in {"turnover", "turnover_penalized", "turnover_penalized_weights"}
    else:
        fn = allocator
        penalized = False

    weights = np.zeros((n_dates, n_assets), dtype=float)
    last = np.zeros(n_assets, dtype=float)
    for t in range(n_dates):
        if t >= lookback and (t - lookback) % rebalance_freq == 0:
            window = returns.iloc[t - lookback + 1 : t + 1].fillna(0.0)
            if penalized:
                prev = pd.Series(last, index=columns) if np.any(last) else None
                target = _align_weights(
                    turnover_penalized_weights(window, prev_weights=prev), columns
                )
            else:
                target = _align_weights(fn(window), columns)
            if model.max_turnover is not None:
                delta = target - last
                gross = float(np.abs(delta).sum())
                if gross > model.max_turnover and gross > 0.0:
                    target = np.maximum(last + delta * (model.max_turnover / gross), 0.0)
            last = target
        weights[t] = last

    weights_df = pd.DataFrame(weights, index=wide.index, columns=columns)
    asset_fwd = wide.pct_change().shift(-1).fillna(0.0)
    gross = (weights_df * asset_fwd).sum(axis=1)
    deltas = weights_df.diff().abs()
    deltas.iloc[0] = weights_df.iloc[0].abs()
    turnover = deltas.sum(axis=1)
    rate = (model.cost_bps + model.slippage_bps + model.bid_ask_bps) / 1e4
    cost = turnover * rate
    if model.volume_impact_bps > 0.0 and volume_wide is not None:
        adv = (
            volume_wide.reindex(index=wide.index, columns=columns)
            .astype(float)
            .rolling(VOLUME_ADV_WINDOW, min_periods=1)
            .mean()
        )
        adv = adv.where(adv > 0.0)
        participation = (deltas / adv).clip(lower=0.0, upper=1.0).fillna(0.0)
        impact_rate = model.volume_impact_bps * np.sqrt(participation) / 1e4
        cost = cost + (deltas * impact_rate).sum(axis=1)
    net = (gross - cost).iloc[:-1].rename("net_return")
    weights_out = weights_df.iloc[:-1].copy()
    turnover_out = turnover.iloc[:-1]
    equity = (1.0 + net).cumprod().rename("equity")
    n = len(net)
    total_return = float(equity.iloc[-1] - 1.0) if n else 0.0
    if n == 0:
        cagr = 0.0
    elif total_return > -1.0:
        cagr = float((1.0 + total_return) ** (periods_per_year / n) - 1.0)
    else:
        cagr = -1.0
    mdd = stats.max_drawdown(net)
    active = net[weights_out.sum(axis=1) != 0.0]
    metrics = BacktestMetrics(
        total_return=total_return,
        cagr=cagr,
        sharpe=stats.sharpe_ratio(net, periods_per_year),
        sortino=stats.sortino_ratio(net, periods_per_year=periods_per_year),
        max_drawdown=mdd,
        calmar=float(cagr / abs(mdd)) if mdd < 0.0 else 0.0,
        volatility=float(net.std(ddof=1) * np.sqrt(periods_per_year)) if n > 1 else 0.0,
        win_rate=float((active > 0.0).mean()) if len(active) else 0.0,
        n_trades=int((turnover_out.to_numpy() > 1e-12).sum()),
    )
    return PortfolioBacktestResult(weights_out, net, equity, metrics)
