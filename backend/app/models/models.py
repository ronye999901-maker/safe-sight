from datetime import datetime, timezone
from sqlalchemy import (
    Column, Integer, String, Float, Boolean, DateTime, ForeignKey, Text, JSON
)
from sqlalchemy.orm import relationship
from app.database import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255), nullable=True)
    role = Column(String(50), default="analyst")
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=_utc_now)

class Video(Base):
    __tablename__ = "videos"
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    filepath = Column(String(512), nullable=False)
    duration_sec = Column(Float, nullable=True)
    fps = Column(Float, default=30.0)
    width = Column(Integer, default=1920)
    height = Column(Integer, default=1080)
    total_frames = Column(Integer, default=0)
    status = Column(String(50), default="uploaded")  # uploaded, processing, completed, failed
    uploaded_at = Column(DateTime, default=_utc_now)
    processed_at = Column(DateTime, nullable=True)

    detections = relationship("Detection", back_populates="video", cascade="all, delete-orphan")
    tracks = relationship("Track", back_populates="video", cascade="all, delete-orphan")
    predictions = relationship("RiskPrediction", back_populates="video", cascade="all, delete-orphan")
    events = relationship("RiskEvent", back_populates="video", cascade="all, delete-orphan")

class VideoEvent(Base):
    __tablename__ = "video_events"
    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False)
    timestamp = Column(Float, nullable=False)
    frame_number = Column(Integer, nullable=False)
    event_type = Column(String(100), nullable=False) # collision, near_miss, normal
    confidence = Column(Float, nullable=False)
    metadata_json = Column(JSON, nullable=True)

class Detection(Base):
    __tablename__ = "detections"
    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False)
    frame_number = Column(Integer, nullable=False)
    track_id = Column(Integer, nullable=True)
    class_name = Column(String(50), nullable=False) # car, truck, bus, pedestrian, cyclist
    confidence = Column(Float, nullable=False)
    bbox_x1 = Column(Float, nullable=False)
    bbox_y1 = Column(Float, nullable=False)
    bbox_x2 = Column(Float, nullable=False)
    bbox_y2 = Column(Float, nullable=False)
    video = relationship("Video", back_populates="detections")

class Track(Base):
    __tablename__ = "tracks"
    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False)
    track_id = Column(Integer, nullable=False)
    class_name = Column(String(50), nullable=False)
    start_frame = Column(Integer, nullable=False)
    end_frame = Column(Integer, nullable=False)
    avg_speed = Column(Float, nullable=True)
    video = relationship("Video", back_populates="tracks")

class TrajectoryFeature(Base):
    __tablename__ = "trajectory_features"
    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False)
    frame_number = Column(Integer, nullable=False)
    track_a_id = Column(Integer, nullable=False)
    track_b_id = Column(Integer, nullable=False)
    distance_meters = Column(Float, nullable=True)
    rel_speed = Column(Float, nullable=True)
    ttc_seconds = Column(Float, nullable=True)
    pet_seconds = Column(Float, nullable=True)
    closing_rate = Column(Float, nullable=True)

class RiskPrediction(Base):
    __tablename__ = "risk_predictions"
    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False)
    frame_number = Column(Integer, nullable=False)
    horizon_ms = Column(Integer, default=1000) # 500ms, 1000ms, 1500ms
    risk_score = Column(Float, nullable=False) # 0.0 to 1.0
    risk_level = Column(String(20), nullable=False) # LOW, MEDIUM, HIGH, CRITICAL
    confidence = Column(Float, nullable=False)
    factors_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=_utc_now)
    video = relationship("Video", back_populates="predictions")

class RiskEvent(Base):
    __tablename__ = "risk_events"
    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=True)
    timestamp = Column(DateTime, default=_utc_now)
    risk_level = Column(String(20), nullable=False)
    max_risk_score = Column(Float, nullable=False)
    min_ttc = Column(Float, nullable=True)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    address = Column(String(255), nullable=True)
    resolved = Column(Boolean, default=False)
    video = relationship("Video", back_populates="events")

class Location(Base):
    __tablename__ = "locations"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    risk_index = Column(Float, default=0.0)
    incident_count = Column(Integer, default=0)
    last_incident_at = Column(DateTime, nullable=True)

class ModelRun(Base):
    __tablename__ = "model_runs"
    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String(100), nullable=False)
    model_version = Column(String(50), nullable=False)
    dataset_name = Column(String(100), nullable=False)
    run_date = Column(DateTime, default=datetime.utcnow)
    metrics_json = Column(JSON, nullable=True)
    artifact_path = Column(String(512), nullable=True)

class ModelMetric(Base):
    __tablename__ = "model_metrics"
    id = Column(Integer, primary_key=True, index=True)
    model_run_id = Column(Integer, ForeignKey("model_runs.id"), nullable=False)
    metric_name = Column(String(100), nullable=False)
    metric_value = Column(Float, nullable=False)
    step = Column(Integer, default=0)
