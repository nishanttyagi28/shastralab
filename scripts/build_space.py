"""Assemble a Hugging Face Space upload bundle in an output directory."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")


def build_space(out: Path, root: Path = ROOT) -> Path:
    """Copy only the files needed by the Space image into an empty output directory."""
    out = Path(out)
    root = Path(root)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"output directory must not exist or be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("pyproject.toml", "LICENSE"):
        shutil.copy2(root / name, out / name)
    for src, dst in (
        (root / "shastralab", out / "shastralab"),
        (root / "cockpit", out / "cockpit"),
        (root / "tests" / "fixtures" / "pit", out / "tests" / "fixtures" / "pit"),
    ):
        shutil.copytree(src, dst, ignore=_IGNORE)
    shutil.copy2(root / "deploy" / "hf" / "Dockerfile", out / "Dockerfile")
    shutil.copy2(root / "deploy" / "hf" / "README.md", out / "README.md")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python scripts/build_space.py")
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    print(build_space(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
