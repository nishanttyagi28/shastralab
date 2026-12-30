"""Shared offline fixtures for v4 tests: socket block + real PIT fixture store."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from pathlib import Path

import pytest

from arthaquant import config
from arthaquant.cli import ingest_fixtures

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "pit"


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(self: socket.socket, address: object) -> None:
        raise RuntimeError(f"network disabled in v4 tests: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", deny)


@pytest.fixture(scope="session", autouse=True)
def pit_store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("arthaquant_v4")
    pit_path = root / "pit.duckdb"
    ingest_fixtures(pit_path, FIXTURE_DIR)
    old = (config.PIT_PATH, config.V4_DB_PATH, config.LEDGER_PATH)
    config.PIT_PATH = pit_path
    config.V4_DB_PATH = root / "v4.sqlite"
    config.LEDGER_PATH = root / "audit_ledger.sqlite"
    yield pit_path
    config.PIT_PATH, config.V4_DB_PATH, config.LEDGER_PATH = old
