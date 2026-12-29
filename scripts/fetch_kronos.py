"""Fetch pinned Kronos source and Hugging Face weights (the only Kronos network path)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arthaquant.config import (  # noqa: E402
    HF_HOME,
    KRONOS_MODEL,
    KRONOS_SRC,
    KRONOS_SRC_COMMIT,
    KRONOS_TOKENIZER,
)

KRONOS_REPO = "https://github.com/shiyu-coder/Kronos.git"


def _head_matches() -> bool:
    if not (KRONOS_SRC / ".git").exists() or not (KRONOS_SRC / "model" / "__init__.py").is_file():
        return False
    result = subprocess.run(
        ["git", "-C", str(KRONOS_SRC), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0 and result.stdout.strip() == KRONOS_SRC_COMMIT


def checkout_source() -> None:
    KRONOS_SRC.parent.mkdir(parents=True, exist_ok=True)
    if not (KRONOS_SRC / ".git").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", KRONOS_REPO, str(KRONOS_SRC)],
            check=True,
        )
    if _head_matches():
        return
    subprocess.run(
        ["git", "-C", str(KRONOS_SRC), "fetch", "--depth", "1", "origin", KRONOS_SRC_COMMIT],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(KRONOS_SRC), "checkout", "--detach", KRONOS_SRC_COMMIT],
        check=True,
    )


def download_snapshots() -> None:
    from huggingface_hub import snapshot_download

    HF_HOME.mkdir(parents=True, exist_ok=True)
    for repo_id, revision in (KRONOS_MODEL, KRONOS_TOKENIZER):
        snapshot_download(repo_id=repo_id, revision=revision, cache_dir=str(HF_HOME))


def main() -> int:
    checkout_source()
    download_snapshots()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
