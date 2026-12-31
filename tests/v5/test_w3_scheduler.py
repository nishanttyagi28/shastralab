from __future__ import annotations

import json
import shutil
import sqlite3
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from shastralab import cli, config
from shastralab.api.app import create_app
from shastralab.governance.ledger import AuditLedger, PolicyViolation
from shastralab.jail.promote import evaluate_strategy
from shastralab.paper import book, connect_v4
from shastralab.paper.broker import (
    ALPACA_PAPER_URL,
    AlpacaPaperBroker,
    SimulatedBroker,
    broker_from_env,
)
from shastralab.paper.scheduler import (
    RunReceipt,
    latest_slot,
    next_slot,
    refresh_online,
    run_once,
    run_worker,
    slot_for,
)
from shastralab.pit import snapshot
from shastralab.quant.execution import OrderEvent
from shastralab.strategy import StrategySpec

D1, D2, D3 = (slot_for(date(2021, 6, day)) for day in (1, 2, 3))
FAST = StrategySpec(name="xs_momentum", rebalance_every=1)


def _order(quantity: float, price: float, *, ticker: str = "AAPL", adv: float = 1e8) -> OrderEvent:
    return OrderEvent(
        order_id="a" * 64,
        decided_at=pd.Timestamp(D1),
        ts=pd.Timestamp(D2),
        ticker=ticker,
        quantity=quantity,
        price=price,
        adv=adv,
    )


def _receipt(
    status: Literal["REBALANCED", "HELD", "SKIPPED", "HALTED"], slot: datetime
) -> RunReceipt:
    return RunReceipt(
        run_id="run",
        as_of=slot,
        session_date=slot.date().isoformat(),
        receipt_hash="h",
        strategy_sha256="s",
        snapshot_hash="n",
        broker="simulated",
        status=status,
        nav=1.0,
        gross=0.0,
        n_fills=0,
        n_orders=0,
        target_weights={},
        kill_events=[],
    )


def test_simulated_costs() -> None:
    broker = SimulatedBroker()
    small = broker.execute(_order(0.001, 100.0))
    assert small.cost_bps == pytest.approx(25.0)
    assert not small.partial
    large = broker.execute(_order(0.02, 100.0))
    assert large.partial
    assert abs(large.quantity) == pytest.approx(0.01)


def test_broker_env() -> None:
    assert isinstance(broker_from_env({}), SimulatedBroker)
    scaled = broker_from_env({"SHASTRALAB_AUM": "5000000"})
    assert isinstance(scaled, SimulatedBroker)
    assert scaled.config.aum == 5_000_000.0
    with pytest.raises(ValueError, match="APCA_API_KEY_ID"):
        broker_from_env({"SHASTRALAB_BROKER": "alpaca_paper"})
    with pytest.raises(ValueError, match="APCA_API_SECRET_KEY"):
        broker_from_env({
            "SHASTRALAB_BROKER": "alpaca_paper",
            "APCA_API_KEY_ID": "k",
        })
    with pytest.raises(ValueError):
        broker_from_env({"SHASTRALAB_BROKER": "unknown"})


def test_alpaca_mocked() -> None:
    calls: list[tuple[str, str]] = []
    sleeps: list[float] = []
    order = _order(0.1, 100.0)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "GET" and request.url.path == "/v2/orders:by_client_order_id":
            assert request.url.params["client_order_id"] == order.order_id[:48]
            return httpx.Response(404, json={"error": "not found"})
        if request.method == "POST" and request.url.path == "/v2/orders":
            body = json.loads(request.content)
            assert body == {
                "symbol": "AAPL",
                "qty": "1000000",
                "side": "buy",
                "type": "market",
                "time_in_force": "day",
                "client_order_id": order.order_id[:48],
            }
            return httpx.Response(200, json={"id": "ord-1", "status": "accepted"})
        if request.method == "GET" and request.url.path == "/v2/orders/ord-1":
            return httpx.Response(
                200,
                json={
                    "id": "ord-1",
                    "status": "filled",
                    "filled_qty": "10",
                    "filled_avg_price": "150.5",
                },
            )
        raise AssertionError(f"unexpected request {request.method} {request.url.path}")

    client = httpx.Client(
        base_url=ALPACA_PAPER_URL, transport=httpx.MockTransport(handler)
    )
    try:
        broker = AlpacaPaperBroker(
            client=client, aum=1e7, sleep=sleeps.append
        )
        fill = broker.execute(order)
    finally:
        client.close()
    assert fill.quantity == pytest.approx(1e-6)
    assert fill.price == pytest.approx(150.5)
    assert fill.cost_bps == 0.0
    assert sleeps == [1.0]
    assert calls[0][0] == "GET"

    posted: list[bytes] = []

    def existing(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posted.append(request.content)
            return httpx.Response(500)
        if request.url.path == "/v2/orders:by_client_order_id":
            return httpx.Response(
                200,
                json={
                    "id": "ord-2",
                    "status": "filled",
                    "filled_qty": "5",
                    "filled_avg_price": "99",
                },
            )
        raise AssertionError("unexpected request")

    client2 = httpx.Client(
        base_url=ALPACA_PAPER_URL, transport=httpx.MockTransport(existing)
    )
    try:
        broker2 = AlpacaPaperBroker(client=client2, aum=1e7, sleep=sleeps.append)
        sell = broker2.execute(
            OrderEvent(
                order_id="b" * 40,
                decided_at=pd.Timestamp(D1),
                ts=pd.Timestamp(D2),
                ticker="MSFT",
                quantity=-0.2,
                price=80.0,
            )
        )
        with pytest.raises(ValueError):
            broker2.execute(_order(0.1, 100.0, ticker="TCS.NS"))
    finally:
        client2.close()
    assert not posted
    assert sell.quantity == pytest.approx(-5e-7)
    assert sell.price == pytest.approx(99.0)


def test_run_cycle(
    tmp_path: Path,
    approve_strategy: Callable[..., tuple[Path, Path, str]],
) -> None:
    v4, ledger, receipt_hash = approve_strategy(FAST)
    first = run_once(D1, receipt_hash, FAST, v4_path=v4, ledger_path=ledger)
    assert first.status == "REBALANCED"
    assert first.n_fills == 0
    second = run_once(D2, receipt_hash, FAST, v4_path=v4, ledger_path=ledger)
    assert second.n_fills > 0
    conn = connect_v4(v4)
    try:
        rows = conn.execute(
            "SELECT cost_bps FROM paper_orders WHERE cost_bps IS NOT NULL"
        ).fetchall()
    finally:
        conn.close()
    assert rows
    assert all(float(row["cost_bps"]) > 15.0 for row in rows)
    assert AuditLedger(ledger).verify_chain()


def test_default_strategy_runs(
    tmp_path: Path,
    approve_strategy: Callable[..., tuple[Path, Path, str]],
) -> None:
    spec = StrategySpec(rebalance_every=1)
    v4, ledger, receipt_hash = approve_strategy(spec)
    receipt = run_once(D1, receipt_hash, spec, v4_path=v4, ledger_path=ledger)
    assert receipt.status == "REBALANCED"
    assert len(receipt.target_weights) == 7
    assert abs(sum(receipt.target_weights.values())) < 1e-6


def test_idempotent_and_deterministic(
    tmp_path: Path,
    approve_strategy: Callable[..., tuple[Path, Path, str]],
) -> None:
    v4, ledger, receipt_hash = approve_strategy(FAST)
    second = tmp_path / "second"
    second.mkdir()
    v4b, ledgerb = second / "v4.sqlite", second / "ledger.sqlite"
    shutil.copy2(v4, v4b)
    shutil.copy2(ledger, ledgerb)
    first = run_once(D1, receipt_hash, FAST, v4_path=v4, ledger_path=ledger)
    other = run_once(D1, receipt_hash, FAST, v4_path=v4b, ledger_path=ledgerb)
    assert other.run_hash == first.run_hash
    events_before = len(AuditLedger(ledger).events())
    again = run_once(D1, receipt_hash, FAST, v4_path=v4, ledger_path=ledger)
    assert again == first
    assert len(AuditLedger(ledger).events()) == events_before


def test_runs_immutable(
    tmp_path: Path,
    approve_strategy: Callable[..., tuple[Path, Path, str]],
) -> None:
    v4, ledger, receipt_hash = approve_strategy(FAST)
    run_once(D1, receipt_hash, FAST, v4_path=v4, ledger_path=ledger)
    conn = connect_v4(v4)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE paper_runs SET body_json = '{}'")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM paper_runs")
    finally:
        conn.close()


def test_authorization(
    tmp_path: Path,
    approve_strategy: Callable[..., tuple[Path, Path, str]],
) -> None:
    v4, ledger, receipt_hash = approve_strategy(FAST)
    other_spec = StrategySpec(name="xs_momentum", rebalance_every=2)
    with pytest.raises(PolicyViolation):
        run_once(D1, receipt_hash, other_spec, v4_path=v4, ledger_path=ledger)
    with pytest.raises(PolicyViolation):
        run_once(D1, "0" * 64, FAST, v4_path=v4, ledger_path=ledger)
    early = slot_for(date(2021, 5, 27))
    with pytest.raises(PolicyViolation):
        run_once(early, receipt_hash, FAST, v4_path=v4, ledger_path=ledger)
    with pytest.raises(PolicyViolation):
        book.rebalance(
            as_of=D1,
            target_weights={"AAPL": 0.5},
            receipt_hash=receipt_hash,
            v4_path=v4,
            ledger_path=ledger,
        )


@pytest.mark.parametrize("case", ["drawdown", "cusum", "stale"])
def test_kill_switch(
    case: str,
    tmp_path: Path,
    approve_strategy: Callable[..., tuple[Path, Path, str]],
) -> None:
    if case == "drawdown":
        rules = {"max_drawdown": 0.0}
        when, expected = D1, "DRAWDOWN"
    elif case == "cusum":
        rules = {"cusum_target_mean": 1.0, "cusum_threshold": 0.1}
        when, expected = D1, "CUSUM"
    else:
        rules = None
        when, expected = slot_for(date(2022, 6, 1)), "STALE"
    v4, ledger, receipt_hash = approve_strategy(FAST, kill_rules=rules)
    receipt = run_once(when, receipt_hash, FAST, v4_path=v4, ledger_path=ledger)
    assert receipt.status == "HALTED"
    assert receipt.n_orders == 0
    assert expected in receipt.kill_events
    assert AuditLedger(ledger).verify_chain()


def test_out_of_order(
    tmp_path: Path,
    approve_strategy: Callable[..., tuple[Path, Path, str]],
) -> None:
    v4, ledger, receipt_hash = approve_strategy(FAST)
    run_once(D2, receipt_hash, FAST, v4_path=v4, ledger_path=ledger)
    with pytest.raises(PolicyViolation, match="out-of-order"):
        run_once(D1, receipt_hash, FAST, v4_path=v4, ledger_path=ledger)


def test_holiday_skipped(
    tmp_path: Path,
    approve_strategy: Callable[..., tuple[Path, Path, str]],
) -> None:
    v4, ledger, receipt_hash = approve_strategy(FAST)
    holiday = slot_for(date(2021, 7, 5))
    receipt = run_once(holiday, receipt_hash, FAST, v4_path=v4, ledger_path=ledger)
    assert receipt.status == "SKIPPED"
    assert receipt.n_orders == 0


def test_refresh_called(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approve_strategy: Callable[..., tuple[Path, Path, str]],
) -> None:
    v4, ledger, receipt_hash = approve_strategy(FAST)
    calls: list[datetime] = []

    def refresh(when: datetime) -> dict[str, int]:
        calls.append(when)
        return {}

    first = run_once(
        D1, receipt_hash, FAST, refresh=refresh, v4_path=v4, ledger_path=ledger
    )
    second = run_once(
        D1, receipt_hash, FAST, refresh=refresh, v4_path=v4, ledger_path=ledger
    )
    assert first == second
    assert calls == [D1]
    monkeypatch.setattr(config, "PIT_PATH", tmp_path / "online.duckdb")
    payload = {
        "chart": {
            "result": [{
                "timestamp": [1622592000],
                "indicators": {
                    "quote": [{
                        "open": [1], "high": [1], "low": [1], "close": [1], "volume": [1],
                    }]
                },
            }]
        }
    }
    counts = refresh_online(
        D1, ["AAPL"], lambda url: json.dumps(payload).encode()
    )
    assert counts["pit_bars"] == 1


def test_slots_and_worker() -> None:
    friday = datetime(2021, 6, 4, 23, 0, tzinfo=UTC)
    assert next_slot(friday) == datetime(2021, 6, 7, 22, 0, tzinfo=UTC)
    saturday = datetime(2021, 6, 5, 12, 0, tzinfo=UTC)
    assert latest_slot(saturday) == datetime(2021, 6, 4, 22, 0, tzinfo=UTC)
    with pytest.raises(ValueError):
        slot_for(date(2021, 6, 5))
    now = [friday]
    calls: list[datetime] = []

    def clock() -> datetime:
        return now[0]

    def sleep(seconds: float) -> None:
        now[0] += timedelta(seconds=seconds)

    def job(slot: datetime) -> RunReceipt:
        calls.append(slot)
        return _receipt("REBALANCED", slot)

    assert run_worker(job, max_runs=2, clock=clock, sleep=sleep) == 2
    assert calls == [
        datetime(2021, 6, 7, 22, 0, tzinfo=UTC),
        datetime(2021, 6, 8, 22, 0, tzinfo=UTC),
    ]
    now2 = [friday]
    halted = run_worker(
        lambda slot: _receipt("HALTED", slot),
        max_runs=5,
        clock=lambda: now2[0],
        sleep=lambda seconds: now2.__setitem__(0, now2[0] + timedelta(seconds=seconds)),
    )
    assert halted == 1


def test_evaluate_strategy(tmp_path: Path) -> None:
    when = datetime(2021, 12, 31, 23, 59, tzinfo=UTC)
    v4, ledger = tmp_path / "promote.sqlite", tmp_path / "promote_ledger.sqlite"
    with snapshot.freeze(when) as snap:
        first = evaluate_strategy(
            snap, FAST, n_probes=2, n_boot=50, v4_path=v4, ledger_path=ledger
        )
        second = evaluate_strategy(
            snap, FAST, n_probes=2, n_boot=50, v4_path=v4, ledger_path=ledger
        )
    assert len(first.gates) == 8
    assert first.verdict == "JAILED"
    g0 = next(gate for gate in first.gates if gate.gate == "G0")
    assert g0.passed
    assert second.trial_id == first.trial_id


def test_cli_and_api(tmp_path: Path) -> None:
    assert cli.main(["paper", "runs"]) == 0
    client = TestClient(create_app(tmp_path))
    bad = client.post(
        "/api/v5/paper/run",
        json={
            "as_of": D1.isoformat(),
            "receipt_hash": "0" * 64,
            "spec": FAST.model_dump(mode="json"),
        },
    )
    assert bad.status_code == 409
    runs = client.get("/api/v5/paper/runs")
    assert runs.status_code == 200
