"""Phase 5 Virtual Lab API tests: health, config, calibration, WebSocket."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.server.app import app


def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert set(body["modalities"]) == {"eeg", "semg", "fnirs", "thermal",
                                           "mag", "imu", "pupil"}


def test_config_update_round_trip():
    with TestClient(app) as client:
        resp = client.post("/api/config", json={
            "mains_uv": 9.5, "motion_deg": 0.3, "skull_scale": 1.1,
            "tmr_floor_pT": 7.0,
            "modalities": {"eeg": True, "mag": False},
        })
        assert resp.status_code == 200
        cfg = resp.json()["config"]
        assert cfg["mains_uv"] == 9.5
        assert cfg["motion_deg"] == 0.3
        assert cfg["tmr_floor_pT"] == 7.0
        assert cfg["modalities"]["mag"] is False
        assert cfg["modalities"]["eeg"] is True


def test_calibration_endpoint_computes_real_metrics():
    with TestClient(app) as client:
        resp = client.post("/api/run_calibration")
        assert resp.status_code == 200
        body = resp.json()
        assert body["calibration_trials"] == 10  # the 5-second session
        assert 0.0 <= body["accuracy_after_pct"] <= 100.0
        assert body["calibration_wall_time_s"] < 10.0
        assert 0.0 <= body["errp_detection_rate"] <= 1.0


def test_websocket_streams_trials_and_accepts_config():
    with TestClient(app) as client, client.websocket_connect("/ws/stream") as ws:
        import json

        msg = json.loads(ws.receive_text())
        assert msg["type"] == "trial"
        assert "eeg_oz" in msg and "mag" in msg and "pupil" in msg
        assert len(msg["t"]) == len(msg["eeg_oz"])
        assert -60 < msg["mag_snr_db"] < 60
        ws.send_text(json.dumps({
            "type": "config",
            "config": {"mains_uv": 3.0, "modalities": {"eeg": False}},
        }))
        msg2 = json.loads(ws.receive_text())
        assert msg2["config"]["mains_uv"] == 3.0
        assert msg2["config"]["modalities"]["eeg"] is False


def test_dashboard_served_and_responsive():
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.text
        assert "viewport" in html  # mobile responsive
        for mod in ("EEG", "SEM", "MAG", "IMU"):
            assert mod.upper() in html.upper()
        assert "RUN 5-SECOND CALIBRATION" in html
