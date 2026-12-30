from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from shastralab.config import ALL_TICKERS, DATA_DIR
from shastralab.data.market import fetch_prices
from shastralab.models.kronos import kronos_available
from shastralab.pipeline import run_pipeline

LOCK_NAME = ".refresh.lock"


def _run_eval_gate() -> int:
    script = Path(__file__).resolve().parent.parent / "scripts" / "eval_gate.py"
    return subprocess.run([sys.executable, str(script)], check=False).returncode


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ShastraLab one-shot refresh job")
    parser.add_argument("--once", action="store_true", help="run one refresh and exit")
    parser.add_argument("--job", choices=("daily", "weekly"), required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.once:
        parser.error("--once is required")
    data_dir = args.data_dir if args.data_dir is not None else DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)
    lock_path = data_dir / LOCK_NAME
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        print(f"refresh already running: {lock_path}", file=sys.stderr)
        return 2
    try:
        try:
            os.write(fd, str(os.getpid()).encode("utf-8"))
        finally:
            os.close(fd)
        if args.job == "daily":
            prices = fetch_prices(ALL_TICKERS)
            run_pipeline(
                data_dir=args.data_dir,
                prices=prices,
                kronos=False,
            )
            gate = _run_eval_gate()
            if gate != 0:
                raise RuntimeError(f"eval gate failed with exit code {gate}")
        else:
            prices = fetch_prices(force=True)
            run_pipeline(
                data_dir=args.data_dir,
                prices=prices,
                kronos=kronos_available(),
            )
        return 0
    except Exception as exc:
        print(f"refresh {args.job} failed: {exc}", file=sys.stderr)
        return 1
    finally:
        lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
