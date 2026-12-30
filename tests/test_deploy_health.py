from __future__ import annotations

import tomllib
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from shastralab.api.app import create_app

ROOT = Path(__file__).resolve().parents[1]
EXISTING_KEYS = {
    "status",
    "warehouse_ready",
    "ledger_ready",
    "counts",
    "kronos_available",
    "ledger_chain_ok",
    "warehouse_updated_at",
}


def test_health_exposes_deploy_fields(tmp_path: Path) -> None:
    app = create_app(tmp_path)
    resp = TestClient(app).get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert EXISTING_KEYS <= body.keys()
    assert body["version"] == app.version
    assert isinstance(body["asset_count"], int) and body["asset_count"] > 0
    assert "last_pipeline_run" in body and "eval_summary" in body


def test_health_cors_allows_portfolio_hub(tmp_path: Path) -> None:
    resp = TestClient(create_app(tmp_path)).get(
        "/health", headers={"Origin": "https://nishant-tyagi-six.vercel.app"}
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") in {
        "*",
        "https://nishant-tyagi-six.vercel.app",
    }


def test_deploy_files_exist_and_parse() -> None:
    render = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    service = render["services"][0]
    assert service["name"] == "shastralab-api"
    assert service["runtime"] == "docker"
    assert service["plan"] == "free"
    assert service["healthCheckPath"] == "/health"
    env = {item["key"]: item["value"] for item in service["envVars"]}
    assert env == {"HF_HUB_OFFLINE": "1", "SHASTRA_RAG_BACKEND": "cited"}

    config = tomllib.loads((ROOT / ".streamlit/config.toml").read_text(encoding="utf-8"))
    assert config["server"]["headless"] is True
    assert config["theme"]["base"] == "light"
    assert config["theme"]["backgroundColor"] == "#FFFFFF"

    reqs = {
        line.strip()
        for line in (ROOT / "ui/requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert {"streamlit", "altair", "httpx", "pandas"} <= reqs
