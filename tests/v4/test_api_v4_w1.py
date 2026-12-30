from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from arthaquant.api.app import create_app
from arthaquant.pit import snapshot


def test_ws_scrub_roundtrip(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    as_of_text = "2020-03-11T21:00:00+00:00"
    with snapshot.freeze(datetime(2020, 3, 11, 21, 0, tzinfo=UTC)) as snap:
        expected_hash = snap.hash
    with client.websocket_connect("/ws/cockpit") as ws:
        ws.send_json({"type": "scrub", "as_of": as_of_text})
        snap_msg = ws.receive_json()
        assert snap_msg["type"] == "snapshot"
        assert snap_msg["as_of"] == as_of_text
        assert snap_msg["snapshot_hash"] == expected_hash
        panel_msg = ws.receive_json()
    assert panel_msg["type"] == "panel"
    assert panel_msg["panel"] == "timetravel"
    assert panel_msg["snapshot_hash"] == snap_msg["snapshot_hash"]
    assert panel_msg["as_of"] == as_of_text
    data = panel_msg["data"]
    assert data["as_of"] == as_of_text
    assert data["axis_end"] == "2021-12-31"
    assert data["bars"]
    assert data["macro"]["series"] == "PAYEMS"
    assert data["macro"]["points"]
    assert data["macro"]["revisions"] is not None


def test_v4_rest_endpoints_and_cockpit(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    resp = client.get("/api/v4/pit/snapshot", params={"as_of": "2020-03-11T21:00:00+00:00"})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["snapshot_hash"]) == 64
    assert body["row_counts"]["bars"] > 0
    rev = client.get(
        "/api/v4/pit/revisions",
        params={
            "series": "PAYEMS",
            "obs_date": "2020-02-01",
            "as_of": "2020-03-11T21:00:00+00:00",
        },
    )
    assert rev.status_code == 200
    vintages = rev.json()["vintages"]
    assert len(vintages) >= 2
    assert sum(1 for v in vintages if v["known_by_as_of"]) == 1
    cockpit = client.get("/cockpit/")
    assert cockpit.status_code == 200
    assert "NOT YET KNOWN" in cockpit.text
    js = client.get("/cockpit/panels/timetravel.js")
    assert js.status_code == 200
    assert "revised later" in js.text
