"""Walk-forward backtester: signals from data up to t earn the return from t to t+1.

Row t of every output series is the decision made with prices[:t+1]; the P&L of that row is
realised over (t, t+1]. Transaction costs and slippage are charged on turnover.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from arthaquant.config import TRANSACTION_COST_BPS
from arthaquant.quant import stats
from arthaquant.schemas import BacktestMetrics

PERIODS_PER_YEAR = 252
SLIPPAGE_BPS = 5.0

SignalFn = Callable[[pd.Series], float]


@dataclass(frozen=True)
class BacktestResult:
    positions: pd.Series
    net_returns: pd.Series
    equity: pd.Series
    metrics: BacktestMetrics


def momentum_signal(prices: pd.Series, lookback: int = 20) -> float:
    """+1 when the trailing `lookback` return is positive, else flat."""
    if len(prices) <= lookback:
        return 0.0
    return 1.0 if prices.iloc[-1] > prices.iloc[-1 - lookback] else 0.0


def walk_forward_positions(prices: pd.Series, signal: SignalFn, warmup: int = 0) -> pd.Series:
    """Position at t = signal(prices[:t+1]), computed on the prefix only."""
    values = np.zeros(len(prices))
    for t in range(warmup, len(prices)):
        values[t] = signal(prices.iloc[: t + 1])
    return pd.Series(values, index=prices.index, name="position")


def backtest_positions(
    prices: pd.Series,
    positions: pd.Series,
    cost_bps: float = TRANSACTION_COST_BPS,
    slippage_bps: float = SLIPPAGE_BPS,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> BacktestResult:
    """Apply positions[t] (decided with data <= t) to prices[t+1]/prices[t] - 1, net of costs."""
    pos = positions.reindex(prices.index).fillna(0.0).astype(float)
    rate = (cost_bps + slippage_bps) / 1e4
    asset = prices.astype(float).pct_change().shift(-1)
    turnover = pos.diff().abs().fillna(pos.abs())
    net = (pos * asset - turnover * rate).iloc[:-1]
    pos, turnover = pos.iloc[:-1], turnover.iloc[:-1]
    equity = (1.0 + net).cumprod()
    n = len(net)
    total_return = float(equity.iloc[-1] - 1.0) if n else 0.0
    if n == 0:
        cagr = 0.0
    elif total_return > -1.0:
        cagr = float((1.0 + total_return) ** (periods_per_year / n) - 1.0)
    else:
        cagr = -1.0
    mdd = stats.max_drawdown(net)
    active = net[pos != 0.0]
    metrics = BacktestMetrics(
        total_return=total_return,
        cagr=cagr,
        sharpe=stats.sharpe_ratio(net, periods_per_year),
        sortino=stats.sortino_ratio(net, periods_per_year=periods_per_year),
        max_drawdown=mdd,
        calmar=float(cagr / abs(mdd)) if mdd < 0.0 else 0.0,
        volatility=float(net.std(ddof=1) * np.sqrt(periods_per_year)) if n > 1 else 0.0,
        win_rate=float((active > 0.0).mean()) if len(active) else 0.0,
        n_trades=int((turnover.to_numpy() > 1e-12).sum()),
    )
    return BacktestResult(pos, net.rename("net_return"), equity.rename("equity"), metrics)


def run_backtest(
    prices: pd.Series,
    signal: SignalFn,
    warmup: int = 0,
    cost_bps: float = TRANSACTION_COST_BPS,
    slippage_bps: float = SLIPPAGE_BPS,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> BacktestResult:
    """Strict walk-forward: the prefix-only signal is re-evaluated at every date."""
    positions = walk_forward_positions(prices, signal, warmup)
    return backtest_positions(prices, positions, cost_bps, slippage_bps, periods_per_year)
