"""Deterministic daily paper-trading scheduler with immutable run receipts."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from shastralab import config
from shastralab.governance.ledger import PolicyViolation
from shastralab.hashing import canonical_json, sha256_json
from shastralab.paper import (
    _verify_cert_row,
    append_ledger,
    connect_v4,
    get_receipt,
    killswitch,
    load_components,
    verify_receipt,
)
from shastralab.paper.book import (
    STRATEGY_KIND,
    rebalance_strategy,
    tick,
)
from shastralab.paper.broker import BrokerAdapter, SimulatedBroker
from shastralab.pit import calendar as cal
from shastralab.pit import snapshot
from shastralab.pit.ingest_market import Fetch, ingest_market_online
from shastralab.pit.snapshot import bars_tr
from shastralab.strategy import (
    StrategySpec,
    is_rebalance_bar,
    market_panel,
    strategy_sha256,
)

RUN_TIME = dt_time(22, 0)
RefreshFn = Callable[[datetime], dict[str, int]]


class RunReceipt(BaseModel):
    model_config = ConfigDict(frozen=True)
    run_id: str
    as_of: datetime
    session_date: str | None
    receipt_hash: str
    strategy_sha256: str
    snapshot_hash: str
    broker: str
    status: Literal["REBALANCED", "HELD", "SKIPPED", "HALTED"]
    nav: float
    gross: float
    n_fills: int
    n_orders: int
    target_weights: dict[str, float]
    kill_events: list[str]

    @property
    def run_hash(self) -> str:
        return sha256_json(self.model_dump(mode="json"))


def slot_for(day: date) -> datetime:
    if day.weekday() >= 5:
        raise ValueError(f"weekend has no slot: {day.isoformat()}")
    return datetime.combine(day, RUN_TIME, tzinfo=UTC)


def latest_slot(now: datetime) -> datetime:
    when = cal.require_utc(now)
    day = when.date()
    for _ in range(8):
        if day.weekday() < 5:
            slot = slot_for(day)
            if slot <= when:
                return slot
        day -= timedelta(days=1)
    raise ValueError("no slot found")


def next_slot(now: datetime) -> datetime:
    when = cal.require_utc(now)
    day = when.date()
    for _ in range(8):
        if day.weekday() < 5:
            slot = slot_for(day)
            if slot > when:
                return slot
        day += timedelta(days=1)
    raise ValueError("no slot found")


def refresh_offline(as_of: datetime) -> dict[str, int]:
    if not Path(config.PIT_PATH).exists():
        from shastralab.cli import ingest_fixtures

        return ingest_fixtures()
    return {}


def refresh_online(
    as_of: datetime, tickers: Sequence[str], fetch: Fetch
) -> dict[str, int]:
    start = as_of.date() - timedelta(days=7)
    end = as_of.date() + timedelta(days=1)
    return ingest_market_online(list(tickers), start, end, fetch)


def _authorize(
    as_of: datetime,
    receipt_hash: str,
    spec: StrategySpec,
    *,
    check_git: bool,
    v4_path: Path | None,
    ledger_path: Path | None,
) -> Any:
    if not verify_receipt(
        receipt_hash,
        v4_path=v4_path,
        ledger_path=ledger_path,
        check_git=check_git,
    ):
        raise PolicyViolation("paper run requires a verified APPROVED receipt")
    row = get_receipt(receipt_hash, v4_path=v4_path)
    if row is None or str(row["kind"]) != STRATEGY_KIND:
        raise PolicyViolation("paper run requires a strategy receipt")
    comp = load_components(receipt_hash, v4_path=v4_path)
    if comp is None:
        raise PolicyViolation("receipt components missing")
    if comp.target_weights or comp.ast_sha256 != strategy_sha256(spec):
        raise PolicyViolation("receipt strategy hash does not match spec")
    if as_of < _verify_cert_row(comp, v4_path):
        raise PolicyViolation("as_of is inside the certified window")
    return comp


def _check_existing(
    run_id: str, as_of: datetime, v4_path: Path | None
) -> RunReceipt | None:
    conn = connect_v4(v4_path)
    try:
        row = conn.execute(
            "SELECT body_json FROM paper_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is not None:
            return RunReceipt.model_validate_json(str(row["body_json"]))
        later = conn.execute(
            "SELECT 1 FROM paper_runs WHERE as_of > ? LIMIT 1",
            (as_of.isoformat(),),
        ).fetchone()
    finally:
        conn.close()
    if later is not None:
        raise PolicyViolation("out-of-order run")
    return None


def _order_targets(order_ids: list[str], v4_path: Path | None) -> dict[str, float]:
    if not order_ids:
        return {}
    conn = connect_v4(v4_path)
    try:
        marks = ",".join(["?"] * len(order_ids))
        rows = conn.execute(
            f"SELECT ticker, target_weight FROM paper_orders WHERE order_id IN ({marks})",
            order_ids,
        ).fetchall()
    finally:
        conn.close()
    return {str(r["ticker"]): float(r["target_weight"]) for r in rows}


def _save_run(
    receipt: RunReceipt,
    run_id: str,
    receipt_hash: str,
    when: datetime,
    ledger_path: Path | None,
    v4_path: Path | None,
) -> RunReceipt:
    body_json = canonical_json(receipt.model_dump(mode="json"))
    stored = RunReceipt.model_validate_json(body_json)
    seq = append_ledger(
        "paper",
        "paper.run",
        {
            "run_id": run_id,
            "run_hash": stored.run_hash,
            "as_of": when.isoformat(),
            "status": stored.status,
            "receipt_hash": receipt_hash,
            "faithfulness": 1.0,
        },
        timestamp=when,
        ledger_path=ledger_path,
    )
    conn = connect_v4(v4_path)
    try:
        conn.execute(
            "INSERT INTO paper_runs (run_id, as_of, receipt_hash, run_hash, "
            "body_json, ledger_seq) VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, when.isoformat(), receipt_hash, stored.run_hash, body_json, seq),
        )
        conn.commit()
    finally:
        conn.close()
    return stored


def run_once(
    as_of: datetime,
    receipt_hash: str,
    spec: StrategySpec,
    *,
    broker: BrokerAdapter | None = None,
    refresh: RefreshFn | None = None,
    check_git: bool = True,
    v4_path: Path | None = None,
    ledger_path: Path | None = None,
) -> RunReceipt:
    when = cal.require_utc(as_of)
    if when != slot_for(as_of.date()):
        raise ValueError("as_of must equal the daily slot")
    if any(cal.market_of(ticker) == "CRYPTO" for ticker in spec.tickers):
        raise ValueError("paper scheduler supports exchange-traded tickers only")
    active_broker = broker or SimulatedBroker()
    comp = _authorize(
        when, receipt_hash, spec, check_git=check_git,
        v4_path=v4_path, ledger_path=ledger_path,
    )
    run_id = sha256_json({"as_of": when.isoformat(), "receipt_hash": receipt_hash})
    cached = _check_existing(run_id, when, v4_path)
    if cached is not None:
        return cached
    (refresh or refresh_offline)(when)
    if comp.kill_rules:
        killswitch.set_rules(comp.kill_rules, v4_path=v4_path)
    halted_exc = False
    report = None
    try:
        report = tick(
            when, v4_path=v4_path, ledger_path=ledger_path, broker=active_broker
        )
    except PolicyViolation:
        if killswitch.book_status(v4_path) != "HALTED":
            raise
        halted_exc = True
    with snapshot.freeze(when) as snap:
        snap_hash = snap.hash
        panel = market_panel(bars_tr(snap, spec.tickers), spec.tickers)
    target_weights: dict[str, float] = {}
    if halted_exc:
        state = killswitch.book_state(v4_path)
        status: Literal["REBALANCED", "HELD", "SKIPPED", "HALTED"] = "HALTED"
        session_date: str | None = None
        nav, gross = float(state["nav"]), float(state["gross"])
        n_fills, n_orders = 0, 0
    else:
        assert report is not None
        session_date = report.session_date
        nav, gross, n_fills = report.nav, report.gross, len(report.fills)
        n_orders = 0
        if report.status == "HALTED":
            status = "HALTED"
        elif (
            report.session_date != when.date().isoformat()
            or panel.close.empty
            or panel.close.index[-1].date() != when.date()
        ):
            status = "SKIPPED"
        elif not is_rebalance_bar(spec, len(panel.close)):
            status = "HELD"
        else:
            reb = rebalance_strategy(
                when, spec, receipt_hash, v4_path=v4_path, ledger_path=ledger_path
            )
            status = "REBALANCED"
            n_orders = reb.n_orders
            target_weights = _order_targets(reb.order_ids, v4_path)
    events = (
        sorted({event.rule for event in killswitch.events(v4_path)})
        if status == "HALTED"
        else []
    )
    draft = RunReceipt(
        run_id=run_id,
        as_of=when,
        session_date=session_date,
        receipt_hash=receipt_hash,
        strategy_sha256=strategy_sha256(spec),
        snapshot_hash=snap_hash,
        broker=active_broker.name,
        status=status,
        nav=nav,
        gross=gross,
        n_fills=n_fills,
        n_orders=n_orders,
        target_weights=target_weights,
        kill_events=events,
    )
    return _save_run(draft, run_id, receipt_hash, when, ledger_path, v4_path)


def list_runs(limit: int = 50, *, v4_path: Path | None = None) -> list[RunReceipt]:
    conn = connect_v4(v4_path)
    try:
        rows = conn.execute(
            "SELECT body_json FROM paper_runs ORDER BY as_of DESC, run_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    finally:
        conn.close()
    return [RunReceipt.model_validate_json(str(row["body_json"])) for row in rows]


def run_worker(
    job: Callable[[datetime], RunReceipt],
    *,
    max_runs: int | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    runs = 0
    while max_runs is None or runs < max_runs:
        slot = next_slot(clock())
        sleep((slot - clock()).total_seconds())
        receipt = job(slot)
        runs += 1
        if receipt.status == "HALTED":
            break
    return runs


__all__ = [
    "RUN_TIME",
    "RefreshFn",
    "RunReceipt",
    "list_runs",
    "next_slot",
    "refresh_offline",
    "refresh_online",
    "run_once",
    "run_worker",
    "slot_for",
    "latest_slot",
]
