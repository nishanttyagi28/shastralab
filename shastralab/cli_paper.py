"""v4 CLI subcommands for the Investment Committee and governed paper book."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import httpx

from shastralab import config
from shastralab.ic import (
    DEFAULT_TICKERS,
    Claim,
    backfill_weekly,
    calibration_report,
    run_debate,
)
from shastralab.jail.promote import evaluate_strategy
from shastralab.paper import (
    ReceiptComponents,
    approve_exact,
    book,
    book_state,
    broker_from_env,
    propose,
)
from shastralab.paper.scheduler import (
    RunReceipt,
    latest_slot,
    list_runs,
    refresh_online,
    run_once,
    run_worker,
)
from shastralab.pit import snapshot
from shastralab.pit.calendar import require_utc
from shastralab.strategy import StrategySpec


def parse_dt(value: str) -> datetime:
    return require_utc(datetime.fromisoformat(value.strip().replace("Z", "+00:00")))


def _claim_line(claim: Claim) -> str:
    mark = "✔" if claim.verified else "✘"
    line = f"  {mark} [{claim.agent} R{claim.round}] {claim.text}"
    if not claim.verified and claim.reject_reason:
        line += f"  ({claim.reject_reason})"
    if claim.evidence is not None:
        if claim.evidence.kind == "sql":
            line += f"  sql_sha={str(claim.evidence.sql_sha256)[:12]}"
        elif claim.evidence.kind == "doc":
            line += f"  doc={claim.evidence.chunk_id} [{claim.evidence.start},{claim.evidence.end})"
    return line


def _ic_debate(args: argparse.Namespace) -> int:
    when = parse_dt(args.as_of)
    with snapshot.freeze(when) as snap:
        result = run_debate(snap, args.ticker, args.horizon)
    print(f"debate_id={result.debate_id}")
    print(f"ticker={result.ticker} as_of={result.as_of.isoformat()}")
    print(f"pooled_prob={result.pooled_prob:.4f} kelly_capped={result.kelly_capped:.4f}")
    print("weights=" + json.dumps(
        {k: round(float(v), 6) for k, v in result.weights.items()}, sort_keys=True))
    for claim in result.claims:
        print(_claim_line(claim))
    return 0


def _ic_calibration(_args: argparse.Namespace) -> int:
    report = calibration_report()
    print(f"n={report['n']}")
    for row in report["leaderboard"]:
        print(
            f"{row['agent']:22s} n={row['n']} brier={row['brier']:.4f} "
            f"REL={row['reliability']:.4f} RES={row['resolution']:.4f} "
            f"UNC={row['uncertainty']:.4f} ECE={row['ece']:.4f} "
            f"BSS={row['bss_vs_skeptic']:.4f}"
        )
    return 0


def _ic_backfill(args: argparse.Namespace) -> int:
    start = date.fromisoformat(args.start) if args.start else None
    end = date.fromisoformat(args.end) if args.end else None
    tickers = ([t.strip() for t in args.tickers.split(",") if t.strip()]
               if args.tickers else list(DEFAULT_TICKERS))
    count = backfill_weekly(start, end, tickers, args.horizon)
    print(f"backfilled_debates={count}")
    return 0


def cmd_ic(args: argparse.Namespace) -> int:
    if args.mode == "calibration":
        return _ic_calibration(args)
    if args.mode == "backfill":
        return _ic_backfill(args)
    return _ic_debate(args)


def _load_components(raw: str) -> ReceiptComponents:
    if raw.startswith("@"):
        raw = Path(raw[1:]).read_text(encoding="utf-8")
    elif Path(raw).is_file():
        raw = Path(raw).read_text(encoding="utf-8")
    return ReceiptComponents.model_validate(json.loads(raw))


def _parse_weights(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    out: dict[str, float] = {}
    for part in raw.split(","):
        key, _, value = part.partition(":")
        if not key or not value:
            raise SystemExit(f"bad weights spec: {raw}")
        out[key.strip()] = float(value)
    return out


def cmd_paper(args: argparse.Namespace) -> int:
    cmd = args.paper_cmd
    try:
        if cmd == "propose":
            comp = _load_components(args.components)
            receipt_hash = propose(args.kind, comp)
            print(f"receipt_hash={receipt_hash}")
            print("status=PROPOSED")
            return 0
        if cmd == "approve":
            approve_exact(args.receipt_hash, args.approver, args.confirm)
            print(f"receipt_hash={args.receipt_hash}")
            print("status=APPROVED")
            return 0
        if cmd == "rebalance":
            when = parse_dt(args.as_of) if args.as_of else None
            report = book.rebalance(
                as_of=when, target_weights=_parse_weights(args.weights),
                receipt_hash=args.receipt_hash,
            )
            print(json.dumps(report.model_dump(mode="json"), sort_keys=True))
            return 0
        if cmd == "tick":
            tick_report = book.tick(parse_dt(args.as_of))
            print(json.dumps(tick_report.model_dump(mode="json"), sort_keys=True))
            return 0
        print(json.dumps(book_state(), sort_keys=True))
        return 0
    except ValueError as exc:
        print(f"error={exc}")
        return 1


def _load_spec(raw: str | None) -> StrategySpec:
    if not raw:
        return StrategySpec()
    return StrategySpec.model_validate_json(Path(raw).read_text(encoding="utf-8"))


def _http_fetch(url: str) -> bytes:
    response = httpx.get(url, timeout=20, headers={"User-Agent": "shastralab"})
    response.raise_for_status()
    return response.content


def _online_refresh(tickers: list[str]) -> Callable[[datetime], dict[str, int]]:
    def refresh(when: datetime) -> dict[str, int]:
        return refresh_online(when, tickers, _http_fetch)

    return refresh


def _run_line(receipt: RunReceipt) -> str:
    payload = {"run_hash": receipt.run_hash, **receipt.model_dump(mode="json")}
    return json.dumps(payload, sort_keys=True)


def _paper_run(args: argparse.Namespace) -> int:
    spec = _load_spec(args.spec)
    broker = broker_from_env()
    refresh: Callable[[datetime], dict[str, int]] | None = (
        _online_refresh(spec.tickers) if args.online else None
    )
    if args.loop:
        last: RunReceipt | None = None

        def job(slot: datetime) -> RunReceipt:
            nonlocal last
            receipt = run_once(
                slot, args.receipt_hash, spec, broker=broker, refresh=refresh
            )
            print(_run_line(receipt))
            last = receipt
            return receipt

        run_worker(job, max_runs=args.max_runs)
        return 3 if last is not None and last.status == "HALTED" else 0
    when = parse_dt(args.as_of) if args.as_of else latest_slot(datetime.now(UTC))
    receipt = run_once(
        when, args.receipt_hash, spec, broker=broker, refresh=refresh
    )
    print(_run_line(receipt))
    return 3 if receipt.status == "HALTED" else 0


def cmd_paper_v5(args: argparse.Namespace) -> int:
    try:
        if args.paper_cmd == "runs":
            for receipt in list_runs(args.limit):
                print(_run_line(receipt))
            return 0
        if args.paper_cmd == "evaluate":
            when = parse_dt(args.as_of)
            spec = _load_spec(args.spec)
            with snapshot.freeze(when) as snap:
                report = evaluate_strategy(snap, spec, args.family)
            print(json.dumps(report.model_dump(mode="json"), sort_keys=True))
            return 0
        return _paper_run(args)
    except ValueError as exc:
        print(f"error={exc}")
        return 1


def demo_w4() -> int:
    if not Path(config.PIT_PATH).exists():
        from shastralab.cli import ingest_fixtures

        ingest_fixtures()
    with snapshot.freeze(datetime(2020, 3, 11, 21, 0, tzinfo=UTC)) as snap:
        result = run_debate(snap, "BTC-USD", 20)
    print(f"ic BTC-USD 2020-03-11 pooled_prob={result.pooled_prob:.4f}")
    for claim in result.claims[:6]:
        print(_claim_line(claim))
    cal = calibration_report()
    print(f"calibration n={cal['n']} agents={sorted(cal['agents'])}")
    state = book_state()
    print(f"paper status={state['status']} nav={state['nav']:.6f} "
          f"orders={len(state['orders'])}")
    print("open http://localhost:8000/cockpit")
    return 0


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_ic = sub.add_parser("ic")
    p_ic.add_argument(
        "mode", nargs="?", choices=["debate", "backfill", "calibration"], default="debate"
    )
    p_ic.add_argument("--ticker", default="BTC-USD")
    p_ic.add_argument("--as-of", default="2020-03-11T21:00:00+00:00")
    p_ic.add_argument("--horizon", type=int, default=20)
    p_ic.add_argument("--weekly", action="store_true")
    p_ic.add_argument("--start", default=None)
    p_ic.add_argument("--end", default=None)
    p_ic.add_argument("--tickers", default=None)
    p_ic.set_defaults(func=cmd_ic)
    p_paper = sub.add_parser("paper")
    psub = p_paper.add_subparsers(dest="paper_cmd", required=True)
    p_prop = psub.add_parser("propose")
    p_prop.add_argument("--kind", default="promotion")
    p_prop.add_argument("--components", required=True)
    p_prop.set_defaults(func=cmd_paper)
    p_app = psub.add_parser("approve")
    p_app.add_argument("receipt_hash")
    p_app.add_argument("--confirm", required=True)
    p_app.add_argument("--approver", default="pm")
    p_app.set_defaults(func=cmd_paper)
    p_reb = psub.add_parser("rebalance")
    p_reb.add_argument("--receipt-hash", required=True)
    p_reb.add_argument("--as-of", default=None)
    p_reb.add_argument("--weights", default=None)
    p_reb.set_defaults(func=cmd_paper)
    p_tick = psub.add_parser("tick")
    p_tick.add_argument("--as-of", required=True)
    p_tick.set_defaults(func=cmd_paper)
    p_status = psub.add_parser("status")
    p_status.set_defaults(func=cmd_paper)
    p_run = psub.add_parser("run")
    p_run.add_argument("--receipt-hash", required=True)
    p_run.add_argument("--as-of", default=None)
    p_run.add_argument("--spec", default=None)
    p_run.add_argument("--online", action="store_true")
    p_run.add_argument("--loop", action="store_true")
    p_run.add_argument("--max-runs", type=int, default=None)
    p_run.set_defaults(func=cmd_paper_v5)
    p_runs = psub.add_parser("runs")
    p_runs.add_argument("--limit", type=int, default=50)
    p_runs.set_defaults(func=cmd_paper_v5)
    p_eval = psub.add_parser("evaluate")
    p_eval.add_argument("--as-of", required=True)
    p_eval.add_argument("--spec", default=None)
    p_eval.add_argument("--family", default="v5")
    p_eval.set_defaults(func=cmd_paper_v5)
