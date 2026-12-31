"""Single bridge between PIT bars and v5 strategies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from shastralab import config
from shastralab.quant.portfolio import (
    NeutralConfig,
    NeutralResult,
    StrategyFn,
    regime_neutral_weights,
)


class StrategySpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: Literal["regime_neutral"] = "regime_neutral"
    sectors: dict[str, str] = Field(
        default_factory=lambda: dict(config.SECTORS), min_length=2, max_length=50
    )
    optimizer: NeutralConfig = NeutralConfig()

    @property
    def tickers(self) -> list[str]:
        return sorted(self.sectors)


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


def build_strategy(spec: StrategySpec) -> StrategyFn:
    def strategy(history: pd.DataFrame, current: Mapping[str, float]) -> dict[str, float]:
        return optimize(history, spec, current).target_weights

    return strategy
