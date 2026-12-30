"""ShastraLab v4 command line interface."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, date, datetime
from pathlib import Path

from shastralab import config
from shastralab.pit import ingest_edgar, ingest_macro, ingest_market, leakage, snapshot, store
from shastralab.pit.calendar import require_utc

FIXTURE_DIR = config.ROOT / "tests" / "fixtures" / "pit"
DEMO_AS_OF_END = datetime(2022, 1, 2, tzinfo=UTC)


def parse_dt(value: str) -> datetime:
    text = value.strip().replace("Z", "+00:00")
    return require_utc(datetime.fromisoformat(text))


def ingest_fixtures(
    pit_path: Path | None = None, fixture_dir: Path = FIXTURE_DIR
) -> dict[str, int]:
    target = config.PIT_PATH if pit_path is None else Path(pit_path)
    store.init_store(target)
    counts: dict[str, int] = {}
    for fn in (
        ingest_market.ingest_market_fixtures,
        ingest_edgar.ingest_edgar_fixtures,
        ingest_macro.ingest_macro_fixtures,
    ):
        for key, value in fn(fixture_dir, target).items():
            counts[key] = counts.get(key, 0) + value
    return counts


def _cmd_ingest(args: argparse.Namespace) -> int:
    if not args.fixtures:
        raise SystemExit("v4 ingest currently supports --fixtures (real 2020-2021 slice)")
    path = Path(args.pit_path) if args.pit_path else None
    fixture_dir = Path(args.fixture_dir) if args.fixture_dir else FIXTURE_DIR
    counts = ingest_fixtures(path, fixture_dir)
    print(f"pit_store={config.PIT_PATH if path is None else path}")
    for table in sorted(counts):
        print(f"  {table}={counts[table]}")
    return 0


def _cmd_freeze(args: argparse.Namespace) -> int:
    as_of = parse_dt(args.as_of)
    path = Path(args.pit_path) if args.pit_path else None
    with snapshot.freeze(as_of, path) as snap:
        print(f"as_of={snap.as_of.isoformat()}")
        print(f"snapshot_hash={snap.hash}")
        print("row_counts=" + json.dumps(snapshot.row_counts(snap), sort_keys=True))
        print("quality_mix=" + json.dumps(snap.quality_mix, sort_keys=True))
    return 0


def audit_builtin_cli(
    name: str, as_of_end: datetime, n_probes: int = 24, seed: int = 42
) -> tuple[leakage.Certificate, str]:
    if name not in leakage.BUILTIN_SIGNALS:
        raise SystemExit(f"unknown builtin signal: {name}")
    signal = leakage.BUILTIN_SIGNALS[name]
    cert = leakage.audit(
        signal, leakage.signal_sha256(signal), as_of_end, n_probes=n_probes, seed=seed
    )
    cert_hash = leakage.persist_certificate(cert)
    return cert, cert_hash


def _cmd_audit(args: argparse.Namespace) -> int:
    cert, cert_hash = audit_builtin_cli(
        args.signal, parse_dt(args.as_of_end), args.n_probes, args.seed
    )
    seq = leakage.certificate_ledger_seq(cert_hash)
    print(f"verdict={cert.verdict}")
    print(f"cert_hash={cert_hash}")
    print(f"ledger_seq={seq}")
    print(f"canary_detected={cert.canary_detected}")
    print("families=" + json.dumps(cert.families, sort_keys=True))
    if cert.first_violation is not None:
        violation = cert.first_violation
        print(f"first_bad_key={violation.first_bad_key}")
        print(f"max_abs_diff={violation.max_abs_diff}")
    return 0


def _demo_hash(cutoff: datetime) -> str:
    with snapshot.freeze(cutoff) as snap:
        print(f"freeze {snap.as_of.isoformat()}: hash={snap.hash}")
        print("  row_counts=" + json.dumps(snapshot.row_counts(snap), sort_keys=True))
        print("  quality_mix=" + json.dumps(snap.quality_mix, sort_keys=True))
        return snap.hash


def _demo_audit(name: str) -> tuple[leakage.Certificate, str]:
    cert, cert_hash = audit_builtin_cli(name, DEMO_AS_OF_END)
    print(f"audit {name}: verdict={cert.verdict} cert_hash={cert_hash}")
    if cert.first_violation is not None:
        v = cert.first_violation
        print(f"  first_bad_key={v.first_bad_key} max_abs_diff={v.max_abs_diff}")
    return cert, cert_hash


def _demo_w1() -> int:
    if not Path(config.PIT_PATH).exists():
        counts = ingest_fixtures()
        print("ingested fixtures: " + json.dumps(counts, sort_keys=True))
    early = datetime(2020, 3, 11, 21, 0, tzinfo=UTC)
    h1 = _demo_hash(early)
    h2 = _demo_hash(datetime(2021, 12, 31, 23, 0, tzinfo=UTC))
    h3 = _demo_hash(early)
    print(f"hash_changed={h1 != h2} hash_repeat_identical={h1 == h3}")
    rev = snapshot.revision_diff("PAYEMS", date(2020, 2, 1))
    print(f"PAYEMS 2020-02-01 vintages={len(rev)}")
    for row in rev.itertuples(index=False):
        print(f"  known_at={row.known_at} value={row.value}")
    _demo_audit("naive_adjclose_momentum")
    _cert, cert_hash = _demo_audit("momentum_20")
    print(f"momentum_20 ledger_seq={leakage.certificate_ledger_seq(cert_hash)}")
    print("open http://localhost:8000/cockpit and drag the scrubber")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    if args.wave == "w1":
        return _demo_w1()
    from shastralab import cli_paper, cli_v4

    if args.wave == "w2":
        return cli_v4.demo_w2()
    if args.wave == "w3":
        return cli_v4.demo_w3()
    return cli_paper.demo_w4()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="shastralab")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest_p = sub.add_parser("ingest")
    ingest_p.add_argument("--fixtures", action="store_true")
    ingest_p.add_argument("--pit-path", default=None)
    ingest_p.add_argument("--fixture-dir", default=None)
    ingest_p.set_defaults(func=_cmd_ingest)
    freeze_p = sub.add_parser("freeze")
    freeze_p.add_argument("--as-of", required=True)
    freeze_p.add_argument("--pit-path", default=None)
    freeze_p.set_defaults(func=_cmd_freeze)
    audit_p = sub.add_parser("audit")
    audit_p.add_argument("--signal", required=True)
    audit_p.add_argument("--as-of-end", required=True)
    audit_p.add_argument("--n-probes", type=int, default=24)
    audit_p.add_argument("--seed", type=int, default=42)
    audit_p.set_defaults(func=_cmd_audit)
    from shastralab import cli_paper, cli_v4

    cli_v4.register(sub)
    cli_paper.register(sub)
    demo_p = sub.add_parser("demo")
    demo_p.add_argument("wave", choices=["w1", "w2", "w3", "w4"])
    demo_p.set_defaults(func=_cmd_demo)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
