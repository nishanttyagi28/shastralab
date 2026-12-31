"""Governed paper book: receipt-gated rebalance, next-open fills, NAV and ticks."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from shastralab.governance.ledger import PolicyViolation
from shastralab.hashing import sha256_json
from shastralab.paper import (
    INITIAL_NAV,
    Fill,
    RebalanceReport,
    TickReport,
    _get_state,
    _latest_close,
    _load_state,
    _set_state,
    append_ledger,
    connect_v4,
    killswitch,
    parse_utc_iso,
    weights_sha256,
)
from shastralab.paper.killswitch import book_state, check_stale
from shastralab.paper.receipts import ReceiptComponents, get_receipt, load_components
from shastralab.pit import calendar as cal
from shastralab.pit import snapshot
from shastralab.pit.snapshot import bars_tr
from shastralab.quant.execution import (
    LEGACY_COSTS,
    ExecutionConfig,
    OrderEvent,
    cash_delta,
    complete_targets,
    simulate_fill,
    trade_notional,
)
from shastralab.quant.portfolio import decide
from shastralab.strategy import StrategySpec, build_strategy, market_panel

__all__ = ["book_state", "current_weights", "rebalance", "rebalance_strategy", "tick"]

def _fill_bar(
    bars: pd.DataFrame, ticker: str, decided: datetime, as_of: datetime
) -> tuple[str, float] | None:
    frame = bars[bars["ticker"] == ticker]
    opens = pd.to_datetime(frame["open_known_at"], utc=True)
    mask = (opens > pd.Timestamp(decided)) & (opens <= pd.Timestamp(as_of))
    mask &= pd.to_numeric(frame["open"], errors="coerce").notna()
    if not bool(mask.any()):
        return None
    chosen = frame.loc[mask].assign(_open_dt=opens[mask]).sort_values("_open_dt").iloc[0]
    return pd.Timestamp(chosen["_open_dt"]).isoformat(), float(chosen["open"])

def _rebalance_weights(
    comp: ReceiptComponents, target_weights: Mapping[str, float] | None
) -> dict[str, float]:
    if target_weights is None:
        if not comp.target_weights:
            raise PolicyViolation("receipt has no target weights")
        return {str(k): float(v) for k, v in comp.target_weights.items()}
    weights = {str(k): float(v) for k, v in target_weights.items()}
    if comp.target_weights_sha256 and weights_sha256(weights) != comp.target_weights_sha256:
        raise PolicyViolation("target_weights do not match receipt target_weights_sha256")
    return weights

def _insert_orders(
    conn: Any, receipt_hash: str, decided: datetime, weights: dict[str, float]
) -> list[str]:
    held = {str(r["ticker"]) for r in conn.execute(
        "SELECT ticker FROM paper_positions WHERE abs(qty) > 1e-12")}
    iso, order_ids = decided.isoformat(), []
    for ticker, weight in complete_targets(weights, held).items():
        order_id = sha256_json(
            {"receipt_hash": receipt_hash, "ticker": ticker, "decided_known_at": iso})
        conn.execute(
            "INSERT OR IGNORE INTO paper_orders (order_id, receipt_hash, ticker, "
            "decided_known_at, target_weight, status) VALUES (?, ?, ?, ?, ?, 'PENDING')",
            (order_id, receipt_hash, ticker, iso, float(weight)))
        order_ids.append(order_id)
    return order_ids

def rebalance(as_of: datetime | None = None, target_weights: Mapping[str, float] | None = None,
              receipt_hash: str = "", *, v4_path: Path | None = None,
              ledger_path: Path | None = None) -> RebalanceReport:
    row = get_receipt(receipt_hash, v4_path=v4_path)
    if row is None or row["status"] != "APPROVED":
        raise PolicyViolation("paper rebalance requires an APPROVED promotion receipt")
    comp = load_components(receipt_hash, v4_path=v4_path)
    if comp is None:
        raise PolicyViolation("receipt components missing")
    weights = _rebalance_weights(comp, target_weights)
    if as_of is not None:
        decided = cal.require_utc(as_of)
    else:
        decided = parse_utc_iso(comp.as_of) if comp.as_of else datetime.now(UTC)
    key = f"rebalance:{receipt_hash}:{decided.isoformat()}"
    if comp.kill_rules:
        killswitch.set_rules(comp.kill_rules, v4_path=v4_path)
    conn = connect_v4(v4_path)
    try:
        cached = _get_state(conn, key)
        if cached is not None:
            return RebalanceReport.model_validate_json(cached)
        order_ids = _insert_orders(conn, receipt_hash, decided, weights)
        seq = append_ledger(
            "paper", "paper.rebalance",
            {"receipt_hash": receipt_hash, "n_orders": len(order_ids),
             "target_weights_sha256": comp.target_weights_sha256, "faithfulness": 1.0},
            timestamp=decided, ledger_path=ledger_path)
        report = RebalanceReport(
            receipt_hash=receipt_hash, decided_known_at=decided,
            n_orders=len(order_ids), order_ids=order_ids, ledger_seq=seq)
        _set_state(conn, key, report.model_dump_json())
        conn.commit()
        return report
    finally:
        conn.close()

def _execute_fill(conn: Any, row: Any, bars: pd.DataFrame, as_of: datetime,
                  state: dict[str, Any], base: float, ledger_path: Path | None) -> Fill | None:
    ticker = str(row["ticker"])
    match = _fill_bar(bars, ticker, parse_utc_iso(str(row["decided_known_at"])), as_of)
    if match is None:
        return None
    fill_time, price = match
    positions: dict[str, tuple[float, float]] = state["positions"]
    qty_old = positions.get(ticker, (0.0, price))[0]
    target = float(row["target_weight"])
    notional = trade_notional(target, base, qty_old, price)
    order = OrderEvent(
        order_id=str(row["order_id"]),
        decided_at=parse_utc_iso(str(row["decided_known_at"])),
        ts=pd.Timestamp(fill_time),
        ticker=ticker,
        quantity=notional / price,
        price=price,
    )
    fill = simulate_fill(order, ExecutionConfig(LEGACY_COSTS, max_participation=None))
    bps = fill.cost_bps
    state["cash"] += cash_delta(fill)
    qty_new = qty_old + fill.quantity
    positions[ticker] = (qty_new, price if qty_new != 0.0 else 0.0)
    conn.execute(
        "UPDATE paper_orders SET status = 'FILLED', fill_event_time = ?, "
        "fill_price = ?, cost_bps = ? WHERE order_id = ?",
        (fill_time, price, bps, str(row["order_id"])))
    append_ledger(
        "paper", "paper.fill",
        {"order_id": str(row["order_id"]), "ticker": ticker, "fill_price": price,
         "quantity": fill.quantity, "cost_bps": bps, "faithfulness": 1.0},
        timestamp=as_of, ledger_path=ledger_path)
    return Fill(
        order_id=str(row["order_id"]), ticker=ticker, target_weight=target,
        fill_event_time=fill_time, fill_price=price, quantity=fill.quantity, cost_bps=bps)

def _apply_fills(v4_path: Path | None, pending: list[Any], bars: pd.DataFrame,
                 as_of: datetime, session_key: str,
                 ledger_path: Path | None) -> tuple[list[Fill], float, float]:
    conn = connect_v4(v4_path)
    try:
        cash, positions, last_nav, _ = _load_state(conn)
        state: dict[str, Any] = {"cash": cash, "positions": positions}
        base = last_nav if last_nav > 0 else INITIAL_NAV
        fills: list[Fill] = []
        for row in pending:
            fill = _execute_fill(conn, row, bars, as_of, state, base, ledger_path)
            if fill is not None:
                fills.append(fill)
        closes = _latest_close(bars)
        values = {t: qty * closes.get(t, avg) for t, (qty, avg) in positions.items()}
        for ticker, (qty, avg) in positions.items():
            if abs(qty) > 1e-12:
                conn.execute(
                    "INSERT OR REPLACE INTO paper_positions (ticker, qty, avg_price, as_of) "
                    "VALUES (?, ?, ?, ?)", (ticker, qty, avg, session_key))
            else:
                conn.execute("DELETE FROM paper_positions WHERE ticker = ?", (ticker,))
        conn.execute("INSERT OR REPLACE INTO paper_cash (id, cash) VALUES (1, ?)",
                     (state["cash"],))
        conn.commit()
        nav = state["cash"] + sum(values.values())
        gross = sum(abs(v) for v in values.values())
        return fills, nav, (gross / nav if abs(nav) > 1e-12 else 0.0)
    finally:
        conn.close()

def _pending_orders(v4_path: Path | None) -> list[Any]:
    conn = connect_v4(v4_path)
    try:
        return conn.execute(
            "SELECT * FROM paper_orders WHERE status = 'PENDING' "
            "ORDER BY decided_known_at, ticker").fetchall()
    finally:
        conn.close()

def _save_tick(v4_path: Path | None, session_key: str, report: TickReport) -> None:
    conn = connect_v4(v4_path)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO paper_nav (as_of, nav, gross, status) VALUES (?, ?, ?, ?)",
            (session_key, report.nav, report.gross, report.status))
        _set_state(conn, f"tick_report:{session_key}", report.model_dump_json())
        conn.commit()
    finally:
        conn.close()

def _run_tick(as_of: datetime, session_key: str, latest_session: Any, bars: pd.DataFrame,
              v4_path: Path | None, ledger_path: Path | None) -> TickReport:
    rules = check_stale(
        as_of, latest_session, v4_path=v4_path, ledger_path=ledger_path)
    conn = connect_v4(v4_path)
    try:
        cached = _get_state(conn, f"tick_report:{session_key}")
        if cached is not None:
            return TickReport.model_validate_json(cached)
        if killswitch.book_status(v4_path) == "HALTED":
            _, _, nav, gross = _load_state(conn)
            report = TickReport(
                as_of=as_of, session_date=session_key, nav=nav, gross=gross, status="HALTED")
            _set_state(conn, f"tick_report:{session_key}", report.model_dump_json())
            conn.commit()
            return report
        prior = [float(r["nav"]) for r in conn.execute(
            "SELECT nav FROM paper_nav WHERE as_of != ? ORDER BY as_of", (session_key,))]
    finally:
        conn.close()
    fills, nav, gross = _apply_fills(
        v4_path, _pending_orders(v4_path), bars, as_of, session_key, ledger_path)
    series = pd.Series([INITIAL_NAV, *prior, nav], dtype=float)
    events = killswitch.enforce(
        as_of, series, series.pct_change().dropna(), rules,
        v4_path=v4_path, ledger_path=ledger_path)
    status = "HALTED" if events else killswitch.book_status(v4_path)
    report = TickReport(
        as_of=as_of, session_date=session_key, nav=nav, gross=gross, status=status,
        fills=fills, kill_events=[e.rule for e in events])
    report.ledger_seq = append_ledger(
        "paper", "paper.tick",
        {"as_of": as_of.isoformat(), "session_date": session_key, "nav": nav,
         "gross": gross, "status": status, "n_fills": len(fills),
         "kill_events": [e.rule for e in events], "faithfulness": 1.0},
        timestamp=as_of, ledger_path=ledger_path)
    _save_tick(v4_path, session_key, report)
    return report

def current_weights(
    bars: pd.DataFrame, *, v4_path: Path | None = None
) -> dict[str, float]:
    conn = connect_v4(v4_path)
    try:
        _, positions, last_nav, _ = _load_state(conn)
    finally:
        conn.close()
    closes = _latest_close(bars)
    base = last_nav if last_nav > 0.0 else INITIAL_NAV
    return {
        ticker: qty * closes.get(ticker, avg) / base
        for ticker, (qty, avg) in positions.items()
    }


def rebalance_strategy(
    as_of: datetime,
    spec: StrategySpec,
    receipt_hash: str,
    *,
    v4_path: Path | None = None,
    ledger_path: Path | None = None,
) -> RebalanceReport:
    when = cal.require_utc(as_of)
    with snapshot.freeze(when) as snap:
        bars = bars_tr(snap, spec.tickers)
    panel = market_panel(bars, spec.tickers)
    weights = decide(
        build_strategy(spec),
        panel.close,
        current_weights(bars, v4_path=v4_path),
    )
    return rebalance(
        when, weights, receipt_hash, v4_path=v4_path, ledger_path=ledger_path
    )


def tick(
    as_of: datetime, *, v4_path: Path | None = None, ledger_path: Path | None = None
) -> TickReport:
    """Idempotent per session_date: fill at next open, mark NAV, kill-check."""
    when = cal.require_utc(as_of)
    with snapshot.freeze(when) as snap:
        bars = bars_tr(snap)
        if bars.empty:
            raise PolicyViolation("no bars in snapshot; refusing to trade")
        bars = bars.copy()
        bars["session_date"] = [pd.Timestamp(v).date() for v in bars["session_date"]]
        latest = max(bars["session_date"])
        return _run_tick(when, latest.isoformat(), latest, bars, v4_path, ledger_path)
