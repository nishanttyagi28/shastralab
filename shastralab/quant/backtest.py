"""Walk-forward backtester: signals from data up to t earn the return from t to t+1.

Row t of every output series is the decision made with prices[:t+1]; the P&L of that row is
realised over (t, t+1]. Execution costs (commission, slippage, half-spread and optional
volume-driven market impact) are charged on turnover; `CostModel.max_turnover` caps the
position change per bar before costs and P&L are computed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from shastralab.config import TRANSACTION_COST_BPS
from shastralab.data.market import dollar_volume
from shastralab.quant import stats
from shastralab.schemas import BacktestMetrics

PERIODS_PER_YEAR = 252
SLIPPAGE_BPS = 5.0
VOLUME_ADV_WINDOW = 20

SignalFn = Callable[[pd.Series], float]


@dataclass(frozen=True)
class BacktestResult:
    positions: pd.Series
    net_returns: pd.Series
    equity: pd.Series
    metrics: BacktestMetrics


@dataclass(frozen=True)
class CostModel:
    cost_bps: float = TRANSACTION_COST_BPS
    slippage_bps: float = SLIPPAGE_BPS
    bid_ask_bps: float = 0.0
    volume_impact_bps: float = 0.0
    max_turnover: float | None = None

    def rate_bps(self, notional: float = 0.0, adv: float | None = None) -> float:
        return (
            self.cost_bps
            + self.slippage_bps
            + self.bid_ask_bps
            + impact_bps(self.volume_impact_bps, abs(notional), adv)
        )


def impact_bps(coef_bps: float, notional: float, adv: float | None) -> float:
    if coef_bps <= 0.0 or adv is None or not np.isfinite(adv) or adv <= 0.0:
        return 0.0
    return float(coef_bps * np.sqrt(np.clip(notional / adv, 0.0, 1.0)))


def _cap_turnover(positions: pd.Series, max_turnover: float | None) -> pd.Series:
    if max_turnover is None:
        return positions
    if max_turnover < 0.0:
        raise ValueError("max_turnover must be non-negative")
    out = np.empty(len(positions), dtype=float)
    prev = 0.0
    for i, target in enumerate(positions.to_numpy(dtype=float)):
        step = float(np.clip(target - prev, -max_turnover, max_turnover))
        prev += step
        out[i] = prev
    return pd.Series(out, index=positions.index, name=positions.name)


def _volume_impact_bps(
    turnover: pd.Series,
    volumes: pd.Series,
    index: pd.Index,
    impact_bps: float,
) -> pd.Series:
    """Square-root market impact from order size relative to trailing ADV, capped at 100% ADV."""
    adv = (
        volumes.reindex(index)
        .astype(float)
        .rolling(VOLUME_ADV_WINDOW, min_periods=1)
        .mean()
    )
    adv = adv.where(adv > 0.0)
    participation = (turnover / adv).clip(lower=0.0, upper=1.0).fillna(0.0)
    return impact_bps * np.sqrt(participation)


def _trade_costs(
    turnover: pd.Series,
    rate: float,
    volumes: pd.Series | None,
    index: pd.Index,
    volume_impact_bps: float,
) -> pd.Series:
    costs = turnover * rate
    if volume_impact_bps > 0.0 and volumes is not None:
        impact = _volume_impact_bps(turnover, volumes, index, volume_impact_bps)
        costs = costs + turnover * impact / 1e4
    return costs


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
    volumes: pd.Series | None = None,
    cost_model: CostModel | None = None,
    ticker: str | None = None,
) -> BacktestResult:
    """Apply positions[t] (decided with data <= t) to prices[t+1]/prices[t] - 1, net of costs."""
    model = cost_model or CostModel(cost_bps=cost_bps, slippage_bps=slippage_bps)
    if volumes is not None and ticker is not None:
        volumes = dollar_volume(
            pd.DataFrame(
                {
                    "ticker": ticker,
                    "volume": volumes.reindex(prices.index).to_numpy(dtype=float),
                    "close": prices.to_numpy(dtype=float),
                },
                index=prices.index,
            )
        )
    pos = positions.reindex(prices.index).fillna(0.0).astype(float)
    pos = _cap_turnover(pos, model.max_turnover)
    asset = prices.astype(float).pct_change().shift(-1)
    turnover = pos.diff().abs().fillna(pos.abs())
    rate = (model.cost_bps + model.slippage_bps + model.bid_ask_bps) / 1e4
    costs = _trade_costs(turnover, rate, volumes, prices.index, model.volume_impact_bps)
    net = (pos * asset - costs).iloc[:-1]
    pos, turnover = pos.iloc[:-1], turnover.iloc[:-1]
    equity = (1.0 + net).cumprod()
    metrics = compute_metrics(
        net,
        net[pos != 0.0],
        int((turnover.to_numpy() > 1e-12).sum()),
        periods_per_year,
    )
    return BacktestResult(pos, net.rename("net_return"), equity.rename("equity"), metrics)


def compute_metrics(
    net: pd.Series,
    active: pd.Series,
    n_trades: int,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> BacktestMetrics:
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
    return BacktestMetrics(
        total_return=total_return,
        cagr=cagr,
        sharpe=stats.sharpe_ratio(net, periods_per_year),
        sortino=stats.sortino_ratio(net, periods_per_year=periods_per_year),
        max_drawdown=mdd,
        calmar=float(cagr / abs(mdd)) if mdd < 0.0 else 0.0,
        volatility=float(net.std(ddof=1) * np.sqrt(periods_per_year)) if n > 1 else 0.0,
        win_rate=float((active > 0.0).mean()) if len(active) else 0.0,
        n_trades=int(n_trades),
    )


def run_backtest(
    prices: pd.Series,
    signal: SignalFn,
    warmup: int = 0,
    cost_bps: float = TRANSACTION_COST_BPS,
    slippage_bps: float = SLIPPAGE_BPS,
    periods_per_year: int = PERIODS_PER_YEAR,
    volumes: pd.Series | None = None,
    cost_model: CostModel | None = None,
    ticker: str | None = None,
) -> BacktestResult:
    """Strict walk-forward: the prefix-only signal is re-evaluated at every date."""
    positions = walk_forward_positions(prices, signal, warmup)
    return backtest_positions(
        prices,
        positions,
        cost_bps,
        slippage_bps,
        periods_per_year,
        volumes,
        cost_model,
        ticker,
    )
