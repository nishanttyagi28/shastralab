from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from shastralab.api.app import create_app
from shastralab.hashing import canonical_json, sha256_json
from shastralab.jail import registry
from shastralab.paper import GitState, ReceiptComponents, receipts
from shastralab.pit import leakage, snapshot
from shastralab.pit.artifacts import Certificate

AS_OF_END = "2022-01-02T00:00:00+00:00"
EARLY = "2020-03-11T21:00:00+00:00"
DECIDE = "2020-03-10T21:00:00+00:00"
FAKE_SHA = "b" * 40
MOMENTUM = ("universe: AAPL, MSFT, SPY, RELIANCE.NS\nsignal: ret(close, 20)\n"
            "long: ret(close, 20) > 0\nshort: ret(close, 20) < 0\nsize: equal\n"
            "rebalance: weekly")
DAILY_REVERSAL = ("universe: AAPL, MSFT, SPY, RELIANCE.NS\nsignal: ret(close, 1)\n"
                  "long: ret(close, 1) < -0.005\nshort: ret(close, 1) > 0.005\n"
                  "size: equal\nrebalance: daily")


def _client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path))


def test_cockpit_serves_all_six_panels(tmp_path: Path) -> None:
    client = _client(tmp_path)
    html = client.get("/cockpit/")
    assert html.status_code == 200
    for name in ("timetravel", "jail", "ic_graph", "wargame", "contagion", "receipts"):
        ref = f"/cockpit/panels/{name}.js"
        assert ref in html.text
        script = client.get(ref)
        assert script.status_code == 200
        assert "export" in script.text


def test_dsl_compile_and_jail_endpoints(tmp_path: Path) -> None:
    client = _client(tmp_path)
    compiled = client.post("/api/v4/dsl/compile", json={"text": MOMENTUM})
    assert compiled.status_code == 200
    body = compiled.json()
    assert body["dsl"].startswith("universe:")
    assert "SELECT" in body["sql"].upper()
    assert "FOLLOWING" not in body["sql"].upper()
    assert len(body["ast_sha256"]) == 64
    bad_text = "universe: AAPL\nsignal: lag(close, -1)\nlong: close > 0\n"
    bad_text += "size: equal\nrebalance: daily"
    bad = client.post("/api/v4/dsl/compile", json={"text": bad_text})
    assert bad.status_code == 422
    assert bad.json()["pos"] == bad_text.index("-1")
    assert bad.json()["error"]

    jail_body = {"text": DAILY_REVERSAL, "family": "api_integration",
                 "as_of": AS_OF_END, "n_probes": 1, "n_boot": 80}
    jail = client.post("/api/v4/jail/evaluate", json=jail_body)
    assert jail.status_code == 200
    report = jail.json()
    assert len(report["gates"]) == 8
    assert report["verdict"] in {"PROMOTED", "JAILED"}
    assert len(report["snapshot_hash"]) == 64
    assert report["autopsy"]["primary_cause"]
    trials = client.get("/api/v4/jail/trials", params={"family": "api_integration"})
    assert trials.status_code == 200
    payload = trials.json()
    assert payload["count"] >= 1
    assert payload["n_trials"] >= 1
    assert payload["trials"][0]["trial_id"] == report["trial_id"]


def test_wargame_and_contagion_endpoints(tmp_path: Path) -> None:
    client = _client(tmp_path)
    weights = {"AAPL": 0.5, "MSFT": 0.5}
    wg_body = {"weights": weights, "scenarios": ["corr_snap_0_9"], "aum": 1e7,
               "horizon": 4, "n_paths": 100, "seed": 7, "as_of": AS_OF_END}
    run = client.post("/api/v4/wargame/run", json=wg_body)
    assert run.status_code == 200
    data = run.json()
    assert len(data["snapshot_hash"]) == 64
    assert len(data["scenarios"]) == 1
    row = data["scenarios"][0]
    assert row["name"] == "corr_snap_0_9"
    assert 0.0 <= row["survival"] <= 1.0
    assert row["survival_ci"][0] <= row["survival"] <= row["survival_ci"][1]
    assert data["heatmap"]
    assert "available" in data["hedge"]

    killer = client.get("/api/v4/wargame/killer",
                        params={"loss": 0.15, "as_of": AS_OF_END})
    assert killer.status_code == 200
    kdata = killer.json()
    assert kdata["calm"]["vector"]
    assert kdata["killer"]["distance"] > 0.0
    assert kdata["killer"]["one_in_n"] >= 1.0

    hedge_body = {"weights": weights, "alpha": 0.95, "budget": 0.002, "as_of": AS_OF_END}
    hedge = client.post("/api/v4/wargame/hedge", json=hedge_body)
    assert hedge.status_code == 200
    hdata = hedge.json()
    assert "available" in hdata
    if hdata["available"]:
        assert hdata["cvar_after"] <= hdata["cvar_before"] + 1e-9

    contagion = client.get("/api/v4/contagion/spillover",
                           params={"window": 30, "as_of": AS_OF_END})
    assert contagion.status_code == 200
    cdata = contagion.json()
    assert cdata["tickers"] == ["^NSEI", "^GSPC", "BTC-USD"]
    assert len(cdata["matrix"]) == 3
    assert all(abs(sum(row) - 1.0) < 1e-9 for row in cdata["matrix"])
    assert set(cdata["net"]) == set(cdata["tickers"])
    assert cdata["rolling"]


def test_ic_debate_calibration_and_backfill(tmp_path: Path) -> None:
    client = _client(tmp_path)
    debate_body = {"ticker": "BTC-USD", "as_of": EARLY, "horizon_days": 20}
    debate = client.post("/api/v4/ic/debate", json=debate_body)
    assert debate.status_code == 200
    data = debate.json()
    assert data["ticker"] == "BTC-USD"
    assert data["graph"]["nodes"]
    assert data["claims"]
    assert any(claim["verified"] for claim in data["claims"])
    assert abs(sum(data["weights"].values()) - 1.0) < 1e-9
    assert "calibration" in data
    assert len(data["snapshot_hash"]) == 64

    cal = client.get("/api/v4/ic/calibration")
    assert cal.status_code == 200
    assert "leaderboard" in cal.json()

    backfill_body = {"start": "2020-01-03", "end": "2020-01-17",
                     "tickers": ["BTC-USD"], "horizon_days": 20}
    backfill = client.post("/api/v4/ic/backfill", json=backfill_body)
    assert backfill.status_code == 200
    assert backfill.json()["n_debates"] == 3
    after = client.get("/api/v4/ic/calibration").json()
    assert after["n"] >= 12
    assert {"Bull", "ForensicShortSeller", "RegimeTail", "Skeptic"} <= set(after["agents"])


def _pending_components() -> ReceiptComponents:
    with snapshot.freeze(datetime(2022, 1, 2, tzinfo=UTC)) as snap:
        snap_hash, mix = snap.hash, dict(snap.quality_mix)
    ast_sha = sha256_json({"dsl": "api_integration"})
    cert = Certificate(
        subject_sha256=ast_sha, snapshot_hash=snap_hash,
        as_of_end=datetime(2022, 1, 2, tzinfo=UTC), n_probes=2, seed=42,
        families={"truncation": True, "execution_timing": True},
        canary_detected=True, quality_mix=mix, revision_flips=0,
        verdict="ZERO_LEAKAGE_DETECTED", first_violation=None,
    )
    cert_hash = leakage.persist_certificate(cert)
    trial_id = sha256_json({"ast_sha256": ast_sha, "snapshot_hash": snap_hash})
    findings = [
        {"gate": "G3", "cause": "OVERFIT", "passed": True, "value": 0.10,
         "threshold": 0.30, "detail": "pbo"},
        {"gate": "G4", "cause": "OVERFIT", "passed": True, "value": 0.97,
         "threshold": 0.95, "detail": "dsr"},
        {"gate": "G5", "cause": "DATA_SNOOPING", "passed": True, "value": 0.03,
         "threshold": 0.05, "detail": "rc"},
    ]

    registry.save_trial({
        "trial_id": trial_id, "family": "api_integration_promotion",
        "dsl_text": MOMENTUM, "ast_sha256": ast_sha, "snapshot_hash": snap_hash,
        "cert_hash": cert_hash, "created_at": registry.now_iso(), "metrics_json": "{}",
        "verdict": "PROMOTED",
        "autopsy_json": canonical_json({
            "primary_cause": "NONE", "findings": findings, "markdown": ""
        }),
        "oos_returns_path": "",
    })
    rules = {"max_drawdown": 0.2, "cusum_threshold": 5.0,
             "cusum_slack": 0.5, "max_stale_sessions": 2.0}
    return ReceiptComponents(
        git_sha=FAKE_SHA, snapshot_hash=snap_hash, ast_sha256=ast_sha,
        cert_hash=cert_hash, trial_id=trial_id, dsr=0.97, pbo=0.10, rc_p=0.03,
        agenteval_report_sha256=sha256_json({"agenteval": "passed"}),
        agenteval_passed=True, wargame_survival_at_limit=0.95,
        target_weights={"AAPL": 0.5, "MSFT": 0.5}, kill_rules=rules,
        as_of=datetime(2022, 1, 2, tzinfo=UTC).isoformat(),
    )


def test_paper_receipt_flow_and_ws_panel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(tmp_path)
    comp = _pending_components()
    monkeypatch.setattr(
        receipts, "git_state", lambda root=None: GitState(sha=FAKE_SHA, clean=True)
    )
    body = {"kind": "promotion", "components": comp.model_dump(mode="json")}
    proposed = client.post("/api/v4/governance/propose", json=body)
    assert proposed.status_code == 200
    receipt_hash = proposed.json()["receipt_hash"]
    wrong = client.post(
        "/api/v4/governance/approve",
        json={"receipt_hash": receipt_hash, "approver": "pm", "confirm": "0" * 64},
    )
    assert wrong.status_code == 409
    confirm = {"receipt_hash": receipt_hash, "approver": "pm", "confirm": receipt_hash}
    approved = client.post("/api/v4/governance/approve", json=confirm)
    assert approved.status_code == 200
    bad_rebalance = client.post(
        "/api/v4/paper/rebalance",
        json={"receipt_hash": "deadbeef", "as_of": DECIDE},
    )
    assert bad_rebalance.status_code == 409
    rebalance = client.post(
        "/api/v4/paper/rebalance", json={"receipt_hash": receipt_hash, "as_of": DECIDE}
    )
    assert rebalance.status_code == 200
    assert rebalance.json()["n_orders"] == 2
    tick = client.post("/api/v4/paper/tick", json={"as_of": EARLY})
    assert tick.status_code == 200
    body = tick.json()
    assert len(body["fills"]) == 2
    assert body["nav"] > 0.0
    assert body["book"]["positions"]
    status = client.get("/api/v4/paper/status")
    assert status.status_code == 200
    payload = status.json()
    assert payload["receipts"]
    assert payload["nav_series"]
    with client.websocket_connect("/ws/cockpit") as ws:
        ws.send_json({"type": "run_paper", "as_of": EARLY})
        message = ws.receive_json()
    assert message["type"] == "panel"
    assert message["panel"] == "receipts"
    assert len(message["snapshot_hash"]) == 64
