"""Broker adapters for paper execution: simulated fills and Alpaca paper stub."""

from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from shastralab.quant.execution import (
    ExecutionConfig,
    FillEvent,
    OrderEvent,
    simulate_fill,
)

ALPACA_PAPER_URL = "https://paper-api.alpaca.markets"
_TERMINAL = {"filled", "canceled", "expired", "rejected", "done_for_day"}
_US_TICKER = re.compile(r"^[A-Z]{1,5}$")


class BrokerAdapter(Protocol):
    @property
    def name(self) -> str: ...

    def execute(self, order: OrderEvent) -> FillEvent: ...


@dataclass(frozen=True)
class SimulatedBroker:
    config: ExecutionConfig = ExecutionConfig()
    name: str = "simulated"

    def execute(self, order: OrderEvent) -> FillEvent:
        return simulate_fill(order, self.config)


@dataclass(frozen=True)
class AlpacaPaperBroker:
    client: httpx.Client
    aum: float = 1e7
    max_polls: int = 5
    sleep: Callable[[float], None] = time.sleep
    name: str = "alpaca_paper"

    def execute(self, order: OrderEvent) -> FillEvent:
        if not _US_TICKER.fullmatch(order.ticker):
            raise ValueError(f"not a US ticker: {order.ticker!r}")
        shares = int(abs(order.quantity) * self.aum)
        if shares == 0:
            return FillEvent(
                order_id=order.order_id,
                decided_at=order.decided_at,
                ts=order.ts,
                ticker=order.ticker,
                quantity=0.0,
                requested=order.quantity,
                price=order.price,
                cost_bps=0.0,
            )
        data = self._lookup_or_submit(order, shares)
        order_id = str(data.get("id", ""))
        status = str(data.get("status", ""))
        polls = self.max_polls
        while status not in _TERMINAL and polls > 0:
            self.sleep(1.0)
            data = self._get_order(order_id)
            status = str(data.get("status", ""))
            polls -= 1
        if status not in _TERMINAL:
            resp = self.client.delete(f"/v2/orders/{order_id}")
            resp.raise_for_status()
            data = self._get_order(order_id)
            status = str(data.get("status", ""))
        if status not in _TERMINAL:
            raise RuntimeError(f"order {order_id} still {status} after cancel")
        sign = 1.0 if order.quantity > 0.0 else -1.0
        return FillEvent(
            order_id=order.order_id,
            decided_at=order.decided_at,
            ts=order.ts,
            ticker=order.ticker,
            quantity=sign * float(data.get("filled_qty") or 0.0) / self.aum,
            requested=order.quantity,
            price=float(data.get("filled_avg_price") or order.price),
            cost_bps=0.0,
        )

    def _lookup_or_submit(self, order: OrderEvent, shares: int) -> dict[str, Any]:
        cid = order.order_id[:48]
        resp = self.client.get(
            "/v2/orders:by_client_order_id", params={"client_order_id": cid}
        )
        if resp.status_code != 404:
            resp.raise_for_status()
            return dict(resp.json())
        payload = {
            "symbol": order.ticker,
            "qty": str(shares),
            "side": "buy" if order.quantity > 0.0 else "sell",
            "type": "market",
            "time_in_force": "day",
            "client_order_id": cid,
        }
        posted = self.client.post("/v2/orders", json=payload)
        posted.raise_for_status()
        return dict(posted.json())

    def _get_order(self, order_id: str) -> dict[str, Any]:
        resp = self.client.get(f"/v2/orders/{order_id}")
        resp.raise_for_status()
        return dict(resp.json())


def _aum_from_env(env: Mapping[str, str]) -> float | None:
    raw = env.get("SHASTRALAB_AUM")
    if raw is None or raw == "":
        return None
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("SHASTRALAB_AUM must be positive")
    return value


def broker_from_env(env: Mapping[str, str] | None = None) -> BrokerAdapter:
    values = os.environ if env is None else env
    name = values.get("SHASTRALAB_BROKER") or "simulated"
    aum = _aum_from_env(values)
    if name == "simulated":
        if aum is None:
            return SimulatedBroker()
        return SimulatedBroker(config=ExecutionConfig(aum=aum))
    if name == "alpaca_paper":
        key = values.get("APCA_API_KEY_ID")
        if not key:
            raise ValueError("APCA_API_KEY_ID is required for alpaca_paper")
        secret = values.get("APCA_API_SECRET_KEY")
        if not secret:
            raise ValueError("APCA_API_SECRET_KEY is required for alpaca_paper")
        client = httpx.Client(
            base_url=ALPACA_PAPER_URL,
            timeout=10,
            headers={
                "APCA-API-KEY-ID": key,
                "APCA-API-SECRET-KEY": secret,
            },
        )
        return AlpacaPaperBroker(
            client=client,
            aum=1e7 if aum is None else aum,
        )
    raise ValueError(f"unknown broker: {name!r}")


__all__ = [
    "ALPACA_PAPER_URL",
    "AlpacaPaperBroker",
    "BrokerAdapter",
    "SimulatedBroker",
    "broker_from_env",
]
