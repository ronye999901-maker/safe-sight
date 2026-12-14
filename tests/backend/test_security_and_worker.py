import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
BACKEND_DIR = os.path.join(ROOT_DIR, "backend")
for path in (BACKEND_DIR, ROOT_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.workers.tasks import process_video_pipeline


def test_signed_token_rejects_tampered_signature():
    with TestClient(app) as client:
        login_res = client.post(
            "/api/auth/login",
            json={"email": "analyst@safesight.ai", "password": "safesight123"},
        )
        assert login_res.status_code == 200
        token = login_res.json()["access_token"]
        assert token.count(".") == 2

        tampered = token[:-4] + ("AAAA" if not token.endswith("AAAA") else "BBBB")
        bad_res = client.get("/api/auth/me", headers={"Authorization": f"Bearer {tampered}"})
        assert bad_res.status_code == 401


def test_cors_allows_vite_dev_origin():
    with TestClient(app) as client:
        res = client.options(
            "/api/health",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert res.status_code == 200
        assert res.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_celery_worker_task_executes_pipeline_cleanly():
    result = process_video_pipeline(video_id=999999, filepath="nonexistent.mp4")
    assert result["video_id"] == 999999
    assert result["status"] == "completed"
