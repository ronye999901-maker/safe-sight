from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, ConfigDict


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "1.0.0"
    environment: str = "development"
    services: Dict[str, str] = Field(default_factory=lambda: {
        "database": "connected",
        "redis": "connected",
        "ml_inference": "ready"
    })
    timestamp: datetime = Field(default_factory=_utc_now)

class VideoCreate(BaseModel):
    filename: str
    filepath: str
    duration_sec: Optional[float] = None
    fps: Optional[float] = 30.0

class VideoResponse(BaseModel):
    id: int
    filename: str
    duration_sec: Optional[float]
    fps: float
    total_frames: int
    status: str
    uploaded_at: datetime
    processed_at: Optional[datetime]

    model_config = ConfigDict(from_attributes=True)

class DetectionSchema(BaseModel):
    frame_number: int
    track_id: Optional[int]
    class_name: str
    confidence: float
    bbox: List[float] # [x1, y1, x2, y2]

class TrackSchema(BaseModel):
    track_id: int
    class_name: str
    start_frame: int
    end_frame: int
    avg_speed: Optional[float]

class SurrogateMetricSchema(BaseModel):
    frame_number: int
    track_a_id: int
    track_b_id: int
    distance_meters: Optional[float]
    relative_speed_mps: Optional[float]
    ttc_seconds: Optional[float]
    pet_seconds: Optional[float]
    closing_rate: Optional[float]

class RiskPredictionSchema(BaseModel):
    frame_number: int
    timestamp_sec: float
    horizon_ms: int
    risk_score: float
    risk_level: str
    confidence: float
    contributing_factors: Optional[Dict[str, Any]] = None

class VideoDetailResponse(VideoResponse):
    detections_count: int = 0
    tracks_count: int = 0
    risk_predictions_count: int = 0
    max_risk_score: float = 0.0
    critical_events_count: int = 0

class RiskEventSchema(BaseModel):
    id: int
    video_id: Optional[int]
    timestamp: datetime
    risk_level: str
    max_risk_score: float
    min_ttc: Optional[float]
    latitude: float
    longitude: float
    address: Optional[str]
    resolved: bool

    model_config = ConfigDict(from_attributes=True)

class LocationRiskSchema(BaseModel):
    id: int
    name: str
    latitude: float
    longitude: float
    risk_index: float
    incident_count: int
    last_incident_at: Optional[datetime]

    model_config = ConfigDict(from_attributes=True)

class AnalyticsSummarySchema(BaseModel):
    total_videos_analyzed: int
    total_near_misses_detected: int
    total_collisions_prevented: int
    avg_system_ttc: float
    risk_distribution: Dict[str, int]
    hourly_trends: List[Dict[str, Any]]

class ModelEvaluationSchema(BaseModel):
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    auc_roc: float
    avg_ttc_error: float
    latency_ms: float
