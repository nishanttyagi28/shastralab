"""Shared execution kernel: order sizing, simulated fills and cash accounting."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import pandas as pd

from shastralab.config import TRANSACTION_COST_BPS
from shastralab.quant.backtest import VOLUME_ADV_WINDOW, CostModel

INITIAL_NAV = 1.0
EPS = 1e-12
V5_COSTS = CostModel(volume_impact_bps=100.0)
LEGACY_COSTS = CostModel(cost_bps=TRANSACTION_COST_BPS, slippage_bps=0.0)


@dataclass(frozen=True)
class ExecutionConfig:
    cost_model: CostModel = V5_COSTS
    aum: float = 1e7
    max_participation: float | None = 0.10

    def __post_init__(self) -> None:
        if not math.isfinite(self.aum) or self.aum <= 0.0:
            raise ValueError("aum must be positive")
        cap = self.max_participation
        if cap is not None and (not math.isfinite(cap) or not 0.0 < cap <= 1.0):
            raise ValueError("max_participation must be in (0, 1]")


@dataclass(frozen=True)
class MarketEvent:
    ts: pd.Timestamp
    i: int
    open: dict[str, float]
    close: dict[str, float]


@dataclass(frozen=True)
class SignalEvent:
    ts: pd.Timestamp
    weights: dict[str, float]


@dataclass(frozen=True)
class OrderEvent:
    order_id: str
    decided_at: pd.Timestamp
    ts: pd.Timestamp
    ticker: str
    quantity: float
    price: float
    adv: float | None = None


@dataclass(frozen=True)
class FillEvent:
    order_id: str
    decided_at: pd.Timestamp
    ts: pd.Timestamp
    ticker: str
    quantity: float
    requested: float
    price: float
    cost_bps: float

    @property
    def partial(self) -> bool:
        return abs(self.quantity) < abs(self.requested) - EPS


Event = MarketEvent | SignalEvent | OrderEvent | FillEvent
FillFn = Callable[[OrderEvent], FillEvent]


def complete_targets(target: Mapping[str, float], held: Iterable[str]) -> dict[str, float]:
    keys = sorted(set(target) | set(held))
    return {str(k): float(target.get(k, 0.0)) for k in keys}


def trade_notional(target_weight: float, nav: float, qty: float, price: float) -> float:
    return target_weight * nav - qty * price


def turnover_scale(
    notionals: Iterable[float], nav: float, cap: float | None
) -> float:
    if cap is None:
        return 1.0
    if cap < 0.0:
        raise ValueError("turnover cap must be non-negative")
    gross = sum(abs(n) for n in notionals)
    if gross <= EPS or nav <= 0.0:
        return 1.0
    return min(1.0, cap / (gross / nav))


def trailing_adv(dollar_volume: pd.DataFrame) -> pd.DataFrame:
    return (
        dollar_volume.astype(float)
        .rolling(VOLUME_ADV_WINDOW, min_periods=1)
        .mean()
    )


def simulate_fill(order: OrderEvent, cfg: ExecutionConfig) -> FillEvent:
    currency = abs(order.quantity) * order.price * cfg.aum
    filled = currency
    quantity = order.quantity
    adv = order.adv
    cap = cfg.max_participation
    if cap is not None and adv is not None and math.isfinite(adv) and adv > 0.0:
        filled = min(currency, cap * adv)
        if currency > 0.0:
            quantity = order.quantity * (filled / currency)
    cost_bps = cfg.cost_model.rate_bps(filled, adv)
    return FillEvent(
        order_id=order.order_id,
        decided_at=order.decided_at,
        ts=order.ts,
        ticker=order.ticker,
        quantity=quantity,
        requested=order.quantity,
        price=order.price,
        cost_bps=cost_bps,
    )


def cash_delta(fill: FillEvent) -> float:
    notional = fill.quantity * fill.price
    return -(notional + abs(notional) * fill.cost_bps / 1e4)
