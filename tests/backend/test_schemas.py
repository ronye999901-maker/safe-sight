import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
BACKEND_DIR = os.path.join(ROOT_DIR, 'backend')
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.app.schemas.schemas import HealthResponse, SurrogateMetricSchema, RiskPredictionSchema

def test_health_response_schema():
    health = HealthResponse(status="healthy", version="1.0.0", environment="test")
    assert health.status == "healthy"
    assert "database" in health.services

def test_surrogate_metric_schema():
    metric = SurrogateMetricSchema(
        frame_number=45,
        track_a_id=1,
        track_b_id=2,
        distance_meters=14.5,
        relative_speed_mps=8.2,
        ttc_seconds=1.77,
        pet_seconds=None,
        closing_rate=8.2
    )
    assert metric.frame_number == 45
    assert metric.ttc_seconds == 1.77
