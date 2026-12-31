"""Startup bootstrap, public-demo app and smoke check for the Hugging Face Space."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from shastralab import config
from shastralab.api.app import create_app
from shastralab.cli import ingest_fixtures
from shastralab.governance.ledger import AuditLedger
from shastralab.paper import connect_v4

BLOCKED_PREFIXES = ("/api/v4/paper/", "/api/v4/governance/", "/api/v5/paper/")
DEFAULT_BASE_URL = "http://127.0.0.1:7860"
_RETRIES = 30
_RETRY_DELAY = 2.0


def _build_pit(pit_path: Path) -> dict[str, int]:
    tmp = pit_path.with_name(f".{pit_path.name}.tmp")
    tmp.unlink(missing_ok=True)
    try:
        counts = ingest_fixtures(tmp)
        os.replace(tmp, pit_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return counts


def bootstrap() -> dict[str, int]:
    """Build fixtures atomically, create the ledger and v4 schema once."""
    pit_path = Path(config.PIT_PATH)
    counts = {} if pit_path.exists() else _build_pit(pit_path)
    AuditLedger(config.LEDGER_PATH)
    connect_v4().close()
    return counts


def create_demo_app() -> FastAPI:
    """Create the public demo app: bootstrapped data, root redirect and blocked writes."""
    bootstrap()
    app = create_app()

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/cockpit/", status_code=307)

    @app.middleware("http")
    async def block_mutations(
        request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        if request.method == "POST" and request.url.path.startswith(BLOCKED_PREFIXES):
            return JSONResponse(
                status_code=403, content={"detail": "disabled on the public demo"}
            )
        return await call_next(request)

    return app


def smoke_check(base_url: str, client: httpx.Client | None = None) -> list[str]:
    """Return failure strings for each failed endpoint check; empty means healthy."""
    base = base_url.rstrip("/")
    failures: list[str] = []
    own = client is None
    http = httpx.Client(timeout=30.0, follow_redirects=True) if own else client
    assert http is not None
    try:

        def request(method: str, path: str, **kwargs: Any) -> httpx.Response | None:
            try:
                return http.request(method, base + path, follow_redirects=True, **kwargs)
            except httpx.HTTPError as exc:
                failures.append(f"{method} {path}: {exc}")
                return None

        def check_json(resp: httpx.Response | None, label: str, expected: int) -> None:
            if resp is not None and resp.status_code != expected:
                failures.append(f"{label}: status {resp.status_code}")

        health = request("GET", "/health")
        if health is not None:
            ok = False
            if health.status_code == 200:
                try:
                    ok = health.json().get("status") == "ok"
                except ValueError:
                    ok = False
            if not ok:
                failures.append(f"GET /health: status {health.status_code}")
        check_json(request("GET", "/api/v5/health"), "GET /api/v5/health", 200)
        for asset in ("/cockpit/app.js", "/cockpit/vendor/echarts.min.js"):
            check_json(request("GET", asset), f"GET {asset}", 200)
        root = request("GET", "/")
        if root is not None and (
            root.status_code != 200
            or root.url.path != "/cockpit/"
            or "panel-v5" not in root.text
        ):
            failures.append(f"GET /: status {root.status_code} url {root.url}")
        optimize = request("POST", "/api/v5/portfolio/optimize", json={})
        if optimize is not None:
            weights = None
            if optimize.status_code == 200:
                try:
                    weights = optimize.json().get("target_weights")
                except ValueError:
                    weights = None
            if not isinstance(weights, dict) or len(weights) != 7:
                failures.append(
                    f"POST /api/v5/portfolio/optimize: status {optimize.status_code}"
                )
    finally:
        if own:
            http.close()
    return failures


def _wait_for_health(client: httpx.Client, base: str) -> None:
    for attempt in range(_RETRIES):
        try:
            if client.get(base + "/health", timeout=5.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        if attempt < _RETRIES - 1:
            time.sleep(_RETRY_DELAY)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m shastralab.deploy")
    parser.add_argument("base_url", nargs="?", default=DEFAULT_BASE_URL)
    args = parser.parse_args(argv)
    base = str(args.base_url).rstrip("/")
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        _wait_for_health(client, base)
        failures = smoke_check(base, client)
    for failure in failures:
        print(failure)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
