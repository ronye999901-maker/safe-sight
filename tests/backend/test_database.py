import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
BACKEND_DIR = os.path.join(ROOT_DIR, "backend")
for path in (BACKEND_DIR, ROOT_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from fastapi.testclient import TestClient
from backend.app.main import app


def test_health_reports_live_database_connection():
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        payload = res.json()
        assert payload["status"] == "healthy"
        assert payload["services"]["database"] == "connected"


def test_video_detail_and_predictions_from_db():
    with TestClient(app) as client:
        videos = client.get("/api/videos/").json()
        assert len(videos) >= 3
        first_id = videos[0]["id"]

        detail = client.get(f"/api/videos/{first_id}")
        assert detail.status_code == 200
        detail_json = detail.json()
        assert detail_json["risk_predictions_count"] > 0
        assert detail_json["tracks_count"] >= 2

        preds = client.get(f"/api/videos/{first_id}/predictions")
        assert preds.status_code == 200
        preds_json = preds.json()
        assert len(preds_json) == detail_json["risk_predictions_count"]
        assert "risk_score" in preds_json[0]

        missing = client.get("/api/videos/999999")
        assert missing.status_code == 404


def test_events_and_model_benchmarks_from_db():
    with TestClient(app) as client:
        events_res = client.get("/api/events/")
        assert events_res.status_code == 200
        events = events_res.json()
        assert len(events) >= 3

        event_id = events[0]["id"]
        original_state = events[0]["resolved"]
        patch_res = client.patch(f"/api/events/{event_id}/resolve", params={"resolved": not original_state})
        assert patch_res.status_code == 200
        assert patch_res.json()["resolved"] is (not original_state)

        # Restore original state
        restore_res = client.patch(f"/api/events/{event_id}/resolve", params={"resolved": original_state})
        assert restore_res.status_code == 200
        assert restore_res.json()["resolved"] is original_state

        bench_res = client.get("/api/analytics/models/benchmark")
        assert bench_res.status_code == 200
        assert len(bench_res.json()) >= 3


def test_auth_login_against_user_table():
    with TestClient(app) as client:
        ok_res = client.post(
            "/api/auth/login",
            json={"email": "analyst@safesight.ai", "password": "safesight123"},
        )
        assert ok_res.status_code == 200
        assert ok_res.json()["user"]["email"] == "analyst@safesight.ai"

        bad_res = client.post(
            "/api/auth/login",
            json={"email": "analyst@safesight.ai", "password": "wrong_password"},
        )
        assert bad_res.status_code == 401

        token = ok_res.json()["access_token"]
        me_res = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me_res.status_code == 200
        assert me_res.json()["email"] == "analyst@safesight.ai"


def test_video_stream_endpoint():
    with TestClient(app) as client:
        videos = client.get("/api/videos/").json()
        first_id = videos[0]["id"]
        stream_res = client.get(f"/api/videos/{first_id}/stream")
        assert stream_res.status_code == 200
        assert stream_res.headers["content-type"].startswith("video/")

        dets_res = client.get(f"/api/videos/{first_id}/detections")
        assert dets_res.status_code == 200
        dets = dets_res.json()
        assert isinstance(dets, list)
        assert len(dets) > 0
        assert len(dets[0]["bbox"]) == 4
