from __future__ import annotations

import importlib.util
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from shastralab import config, deploy
from shastralab.api.app import create_app

ROOT = Path(__file__).resolve().parents[2]
_BOOTSTRAP_COUNTS: dict[str, int] = {}


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    root = tmp_path_factory.mktemp("w4_deploy")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(config, "PIT_PATH", root / "pit.duckdb")
        monkeypatch.setattr(config, "V4_DB_PATH", root / "v4.sqlite")
        monkeypatch.setattr(config, "LEDGER_PATH", root / "audit_ledger.sqlite")
        _BOOTSTRAP_COUNTS.update(deploy.bootstrap())
        with TestClient(deploy.create_demo_app()) as test_client:
            yield test_client


def test_bootstrap_idempotent(client: TestClient) -> None:
    assert _BOOTSTRAP_COUNTS["pit_bars"] > 0
    assert deploy.bootstrap() == {}


def test_smoke_check(client: TestClient) -> None:
    assert deploy.smoke_check("http://testserver", client) == []


def test_smoke_check_reports() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(500))
    with httpx.Client(transport=transport) as http:
        failures = deploy.smoke_check("http://testserver", http)
    assert failures


def test_root_redirect(client: TestClient) -> None:
    resp = client.get("/", follow_redirects=False)
    assert resp.status_code == 307
    assert resp.headers["location"] == "/cockpit/"


def test_demo_blocks_mutations(client: TestClient) -> None:
    assert client.post("/api/v5/paper/run", json={}).status_code == 403
    assert client.post("/api/v4/paper/tick", json={}).status_code == 403
    assert client.get("/api/v5/paper/runs").status_code == 200
    with client.websocket_connect("/ws/cockpit") as ws:
        ws.send_json({"type": "scrub", "as_of": "2020-03-11T21:00:00+00:00"})
        assert ws.receive_json()["type"] == "snapshot"


def test_health_degraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "PIT_PATH", tmp_path / "missing.duckdb")
    resp = TestClient(create_app(tmp_path)).get("/api/v5/health")
    assert resp.status_code == 503
    body = resp.json()
    assert body["pit_ready"] is False
    assert body["status"] == "degraded"


def test_frontmatter() -> None:
    text = (ROOT / "deploy" / "hf" / "README.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    meta = yaml.safe_load(text.split("---", 2)[1])
    assert meta["sdk"] == "docker"
    assert meta["app_port"] == 7860
    assert len(meta["short_description"]) <= 60


def test_dockerfile() -> None:
    text = (ROOT / "deploy" / "hf" / "Dockerfile").read_text(encoding="utf-8")
    for needle in (
        "--uid 1000",
        "USER user",
        "EXPOSE 7860",
        '"7860"',
        "pip install --no-cache-dir -e .",
        "HF_HUB_OFFLINE=1",
    ):
        assert needle in text
    for forbidden in ("KEY", "TOKEN", "SECRET"):
        assert forbidden not in text


def test_build_space(tmp_path: Path) -> None:
    path = ROOT / "scripts" / "build_space.py"
    spec = importlib.util.spec_from_file_location("build_space", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    out = tmp_path / "space"
    assert module.build_space(out) == out
    dockerfile = (out / "Dockerfile").read_text(encoding="utf-8")
    for line in dockerfile.splitlines():
        if not line.strip().startswith("COPY "):
            continue
        parts = [part for part in line.split() if not part.startswith("--")]
        for source in parts[1:-1]:
            assert (out / source).exists(), source
    assert not (out / "tests" / "v4").exists()
    assert not (out / "data").exists()
    assert not list(out.rglob("__pycache__"))
    with pytest.raises(ValueError):
        module.build_space(out)
