"""Event-driven backtest loop sharing the execution kernel with the paper book."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import partial
from typing import Literal

import numpy as np
import pandas as pd

from shastralab.quant.backtest import PERIODS_PER_YEAR, compute_metrics
from shastralab.quant.execution import (
    EPS,
    Event,
    ExecutionConfig,
    FillEvent,
    FillFn,
    MarketEvent,
    OrderEvent,
    SignalEvent,
    cash_delta,
    complete_targets,
    simulate_fill,
    trade_notional,
    trailing_adv,
    turnover_scale,
)
from shastralab.quant.portfolio import StrategyFn, decide
from shastralab.schemas import BacktestMetrics

Execution = Literal["next_open", "next_close"]


@dataclass(frozen=True)
class EventBacktestResult:
    nav: pd.Series
    net_returns: pd.Series
    costs: pd.Series
    weights: pd.DataFrame
    targets: pd.DataFrame
    fills: list[FillEvent]
    metrics: BacktestMetrics


def _validate(
    close: pd.DataFrame,
    open_: pd.DataFrame | None,
    dollar_volume: pd.DataFrame | None,
    execution: Execution,
    warmup: int,
    rebalance_every: int,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    if len(close) < 2:
        raise ValueError("close must contain at least 2 rows")
    if execution not in ("next_open", "next_close"):
        raise ValueError(f"unknown execution: {execution!r}")
    if execution == "next_open" and open_ is None:
        raise ValueError("next_open execution requires open_")
    if warmup < 0:
        raise ValueError("warmup must be non-negative")
    if rebalance_every < 1:
        raise ValueError("rebalance_every must be at least 1")
    close = close.astype(float)
    if not np.isfinite(close.to_numpy()).all() or not (close.to_numpy() > 0.0).all():
        raise ValueError("close contains non-finite or non-positive prices")
    if open_ is not None:
        if not open_.index.equals(close.index):
            raise ValueError("open_ must be identically indexed to close")
        open_ = open_.reindex(columns=close.columns).astype(float)
        if not np.isfinite(open_.to_numpy()).all() or not (open_.to_numpy() > 0.0).all():
            raise ValueError("open_ contains non-finite or non-positive prices")
    if dollar_volume is not None:
        if not dollar_volume.index.equals(close.index):
            raise ValueError("dollar_volume must be identically indexed to close")
        dollar_volume = dollar_volume.reindex(columns=close.columns).astype(float)
    return close, open_, dollar_volume


def run_event_backtest(
    close: pd.DataFrame,
    strategy: StrategyFn,
    *,
    open_: pd.DataFrame | None = None,
    dollar_volume: pd.DataFrame | None = None,
    execution: Execution = "next_open",
    config: ExecutionConfig | None = None,
    warmup: int = 0,
    rebalance_every: int = 1,
    fill: FillFn | None = None,
) -> EventBacktestResult:
    close, open_, dollar_volume = _validate(
        close, open_, dollar_volume, execution, warmup, rebalance_every
    )
    cfg = config or ExecutionConfig()
    fill_fn: FillFn = fill or partial(simulate_fill, cfg=cfg)
    adv = trailing_adv(dollar_volume) if dollar_volume is not None else None
    n_rows, n_cols = len(close), close.shape[1]
    columns = list(close.columns)
    col_idx = {str(c): j for j, c in enumerate(columns)}
    close_mat = close.to_numpy(dtype=float)
    open_mat = open_.to_numpy(dtype=float) if open_ is not None else None
    nav_arr = np.empty(n_rows, dtype=float)
    cost_arr = np.zeros(n_rows, dtype=float)
    weights_arr = np.zeros((n_rows, n_cols), dtype=float)
    targets_arr = np.zeros((n_rows, n_cols), dtype=float)
    has_fill = np.zeros(n_rows, dtype=bool)
    fills: list[FillEvent] = []
    qty: dict[str, float] = {}
    latest = np.zeros(n_cols, dtype=float)
    queue: deque[Event] = deque()
    cash = 1.0
    pending: SignalEvent | None = None
    current_i = 0

    def _drain() -> None:
        nonlocal cash, pending
        while queue:
            event = queue.popleft()
            match event:
                case MarketEvent() if pending is not None:
                    px = event.open if execution == "next_open" else event.close
                    nav0 = cash + sum(q * px[t] for t, q in qty.items())
                    held = [t for t, q in qty.items() if abs(q) > EPS]
                    notionals = {
                        t: trade_notional(w, nav0, qty.get(t, 0.0), px[t])
                        for t, w in complete_targets(pending.weights, held).items()
                    }
                    k = turnover_scale(notionals.values(), nav0, cfg.cost_model.max_turnover)
                    adv_row = adv.loc[pending.ts] if adv is not None else None
                    for ticker in sorted(notionals):
                        notional = k * notionals[ticker]
                        if abs(notional) <= EPS:
                            continue
                        adv_val: float | None = None
                        if adv_row is not None:
                            raw = adv_row.get(ticker)
                            if raw is not None and np.isfinite(float(raw)):
                                adv_val = float(raw)
                        queue.append(OrderEvent(
                            f"{event.i}:{ticker}", pending.ts, event.ts, ticker,
                            notional / px[ticker], px[ticker], adv_val,
                        ))
                    pending = None
                case SignalEvent() as s:
                    pending = s
                    latest[:] = 0.0
                    for ticker, weight in s.weights.items():
                        j = col_idx.get(str(ticker))
                        if j is not None:
                            latest[j] = float(weight)
                case OrderEvent() as o:
                    queue.append(fill_fn(o))
                case FillEvent() as f:
                    cash += cash_delta(f)
                    qty[f.ticker] = qty.get(f.ticker, 0.0) + f.quantity
                    cost_arr[current_i] += abs(f.quantity) * f.price * f.cost_bps / 1e4
                    fills.append(f)
                    has_fill[current_i] = True

    for i, raw_ts in enumerate(close.index):
        current_i = i
        ts = pd.Timestamp(raw_ts)
        close_row = {str(c): float(close_mat[i, j]) for j, c in enumerate(columns)}
        if open_mat is not None:
            open_row = {str(c): float(open_mat[i, j]) for j, c in enumerate(columns)}
        else:
            open_row = dict(close_row)
        queue.append(MarketEvent(ts, i, open_row, close_row))
        _drain()
        nav_val = cash + sum(q * close_row.get(t, 0.0) for t, q in qty.items())
        if nav_val <= 0.0:
            raise ValueError("portfolio ruined")
        nav_arr[i] = nav_val
        current_weights: dict[str, float] = {}
        for ticker, j in col_idx.items():
            weight = qty.get(ticker, 0.0) * close_row[ticker] / nav_val
            weights_arr[i, j] = weight
            current_weights[ticker] = weight
        if i >= warmup and (i - warmup) % rebalance_every == 0:
            weights = decide(strategy, close.iloc[: i + 1], current_weights)
            queue.append(SignalEvent(ts, weights))
            _drain()
        targets_arr[i] = latest

    nav = pd.Series(nav_arr, index=close.index, name="nav")
    prev = nav.shift(1)
    prev.iloc[0] = 1.0
    net_returns = (nav / prev - 1.0).rename("net_return")
    costs = pd.Series(cost_arr, index=close.index, name="costs")
    weights_df = pd.DataFrame(weights_arr, index=close.index, columns=close.columns)
    targets_df = pd.DataFrame(targets_arr, index=close.index, columns=close.columns)
    gross = weights_df.abs().sum(axis=1)
    metrics = compute_metrics(
        net_returns,
        net_returns[gross > EPS],
        int(has_fill.sum()),
        PERIODS_PER_YEAR,
    )
    return EventBacktestResult(
        nav=nav,
        net_returns=net_returns,
        costs=costs,
        weights=weights_df,
        targets=targets_df,
        fills=fills,
        metrics=metrics,
    )
