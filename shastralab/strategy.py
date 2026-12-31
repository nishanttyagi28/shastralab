"""Single bridge between PIT bars and v5 strategies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from shastralab import config
from shastralab.hashing import sha256_json
from shastralab.pit import leakage
from shastralab.quant.event_backtest import (
    EventBacktestResult,
    Execution,
    run_event_backtest,
)
from shastralab.quant.execution import (
    ExecutionConfig,
    FillEvent,
    FillFn,
    OrderEvent,
    simulate_fill,
)
from shastralab.quant.portfolio import (
    NeutralConfig,
    NeutralResult,
    StrategyFn,
    Weights,
    regime_neutral_weights,
)


class StrategySpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: Literal["regime_neutral", "xs_momentum"] = "regime_neutral"
    sectors: dict[str, str] = Field(
        default_factory=lambda: dict(config.SECTORS), min_length=2, max_length=50
    )
    optimizer: NeutralConfig = NeutralConfig()
    rebalance_every: int = Field(default=5, ge=1, le=252)

    @property
    def tickers(self) -> list[str]:
        return sorted(self.sectors)

    @property
    def warmup(self) -> int:
        return self.optimizer.min_obs if self.name == "regime_neutral" else 20


@dataclass(frozen=True)
class MarketPanel:
    open: pd.DataFrame
    close: pd.DataFrame
    dollar_volume: pd.DataFrame


def _pivot(frame: pd.DataFrame, column: str, names: list[str]) -> pd.DataFrame:
    out = frame.pivot_table(
        index="session_date", columns="ticker", values=column, aggfunc="last"
    )
    idx = pd.DatetimeIndex(pd.to_datetime(out.index))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    idx.name = "session_date"
    out.index = idx
    return out.sort_index().reindex(columns=names).astype(float)


def market_panel(bars: pd.DataFrame, tickers: Sequence[str]) -> MarketPanel:
    names = sorted(tickers)
    if bars.empty or not names:
        empty = pd.DataFrame(
            index=pd.DatetimeIndex([], name="session_date"), columns=names, dtype=float
        )
        return MarketPanel(empty.copy(), empty.copy(), empty.copy())
    frame = bars[bars["ticker"].astype(str).isin(names)].copy()
    if frame.empty:
        empty = pd.DataFrame(
            index=pd.DatetimeIndex([], name="session_date"), columns=names, dtype=float
        )
        return MarketPanel(empty.copy(), empty.copy(), empty.copy())
    frame["open_tr"] = (
        frame["open"].astype(float) * frame["close_tr"].astype(float)
        / frame["close"].astype(float)
    )
    frame["dv"] = frame["volume"].astype(float) * frame["close"].astype(float)
    close = _pivot(frame, "close_tr", names)
    open_ = _pivot(frame, "open_tr", names)
    dv = _pivot(frame, "dv", names).fillna(0.0)
    c = close.to_numpy()
    o = open_.to_numpy()
    valid = (
        np.isfinite(c).all(axis=1)
        & (c > 0.0).all(axis=1)
        & np.isfinite(o).all(axis=1)
        & (o > 0.0).all(axis=1)
    )
    idx = close.index[valid]
    return MarketPanel(open_.loc[idx], close.loc[idx], dv.loc[idx])


def optimize(
    close: pd.DataFrame,
    spec: StrategySpec,
    prev: Mapping[str, float] | None = None,
) -> NeutralResult:
    returns = close.pct_change().iloc[1:]
    return regime_neutral_weights(returns, spec.sectors, prev, spec.optimizer)


def xs_momentum(history: pd.DataFrame, current: Mapping[str, float]) -> Weights:
    if len(history) <= 20:
        return {}
    momentum = history.iloc[-1] / history.iloc[-21] - 1.0
    centred = momentum - momentum.mean()
    denom = float(centred.abs().sum())
    if denom <= 1e-12:
        return {}
    return {str(ticker): float(value) for ticker, value in (centred / denom).items()}


def build_strategy(spec: StrategySpec) -> StrategyFn:
    if spec.name == "xs_momentum":
        return xs_momentum

    def strategy(history: pd.DataFrame, current: Mapping[str, float]) -> dict[str, float]:
        return optimize(history, spec, current).target_weights

    return strategy


def strategy_sha256(spec: StrategySpec) -> str:
    return sha256_json(spec.model_dump(mode="json"))


def is_rebalance_bar(spec: StrategySpec, n_rows: int) -> bool:
    i = n_rows - 1
    return i >= spec.warmup and (i - spec.warmup) % spec.rebalance_every == 0


def backtest_spec(
    bars: pd.DataFrame,
    spec: StrategySpec,
    *,
    execution: Execution = "next_open",
    config: ExecutionConfig | None = None,
) -> EventBacktestResult:
    panel = market_panel(bars, spec.tickers)
    return run_event_backtest(
        panel.close,
        build_strategy(spec),
        open_=panel.open,
        dollar_volume=panel.dollar_volume,
        execution=execution,
        config=config,
        warmup=spec.warmup,
        rebalance_every=spec.rebalance_every,
    )


def _bar_datetimes(values: pd.Series) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(values))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx


def _run_targets(
    panel: MarketPanel,
    strategy: StrategyFn,
    warmup: int,
    rebalance_every: int,
    length: int | None = None,
    fill: FillFn | None = None,
) -> pd.DataFrame:
    n = len(panel.close) if length is None else length
    return run_event_backtest(
        panel.close.iloc[:n],
        strategy,
        open_=panel.open.iloc[:n],
        dollar_volume=panel.dollar_volume.iloc[:n],
        warmup=warmup,
        rebalance_every=rebalance_every,
        fill=fill,
    ).targets


def _robust_targets(
    panel: MarketPanel,
    strategy: StrategyFn,
    warmup: int,
    rebalance_every: int,
) -> pd.DataFrame | None:
    last_ts: list[pd.Timestamp] = []
    cfg = ExecutionConfig()

    def tracking_fill(order: OrderEvent) -> FillEvent:
        last_ts.append(order.ts)
        return simulate_fill(order, cfg)

    try:
        return _run_targets(
            panel, strategy, warmup, rebalance_every, fill=tracking_fill
        )
    except ValueError as exc:
        if str(exc) != "portfolio ruined":
            raise
    if last_ts:
        pos = int(panel.close.index.get_indexer([last_ts[-1]])[0])
        if pos >= 2:
            try:
                return _run_targets(
                    panel, strategy, warmup, rebalance_every, pos
                )
            except ValueError as exc:
                if str(exc) != "portfolio ruined":
                    raise
    low, high, best = 2, len(panel.close), None
    while low <= high:
        mid = (low + high) // 2
        try:
            best = _run_targets(panel, strategy, warmup, rebalance_every, mid)
        except ValueError as exc:
            if str(exc) != "portfolio ruined":
                raise
            high = mid - 1
        else:
            low = mid + 1
    return best


def leakage_signal(
    strategy: StrategyFn,
    tickers: Sequence[str],
    *,
    warmup: int = 0,
    rebalance_every: int = 1,
) -> leakage.SignalFn:
    names = sorted(str(t) for t in tickers)

    def signal(bars: pd.DataFrame) -> pd.Series:
        frame = bars[bars["ticker"].astype(str).isin(names)].reset_index(drop=True)
        bar_ts = _bar_datetimes(frame["session_date"])
        dates = [ts.date() for ts in bar_ts]
        ticker_values = frame["ticker"].astype(str)
        index = pd.MultiIndex.from_arrays(
            [dates, ticker_values], names=["session_date", "ticker"]
        )
        if frame.empty:
            return pd.Series(dtype=float, index=index)
        panel = market_panel(frame, names)
        if len(panel.close) < 2:
            return pd.Series(np.zeros(len(frame), dtype=float), index=index)
        targets_frame = _robust_targets(panel, strategy, warmup, rebalance_every)
        if targets_frame is None:
            return pd.Series(np.zeros(len(frame), dtype=float), index=index)
        positions = targets_frame.index.get_indexer(bar_ts, method="ffill")
        targets = targets_frame.reindex(columns=names).to_numpy(dtype=float)
        col_pos = pd.Index(names).get_indexer(ticker_values.to_numpy())
        values = np.zeros(len(frame), dtype=float)
        valid = positions >= 0
        if valid.any():
            values[valid] = targets[positions[valid], col_pos[valid]]
        return pd.Series(values, index=index)

    return signal
