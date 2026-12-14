import os
from datetime import datetime, timezone
from typing import List
from fastapi import APIRouter, UploadFile, File, BackgroundTasks, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.models.models import Video, Detection, Track, RiskPrediction, RiskEvent
from app.schemas.schemas import VideoResponse, VideoDetailResponse, RiskPredictionSchema, DetectionSchema
from app.services.video_service import VideoService
from app.services.pipeline_runner import run_video_inference_task

router = APIRouter()


@router.get("/", response_model=List[VideoResponse])
async def list_videos(db: AsyncSession = Depends(get_db)):
    """List all registered and analyzed traffic video clips from the database"""
    result = await db.execute(select(Video).order_by(Video.id.asc()))
    return result.scalars().all()


@router.get("/{video_id}", response_model=VideoDetailResponse)
async def get_video_detail(video_id: int, db: AsyncSession = Depends(get_db)):
    """Get detailed analysis status, metrics, and summary for a video clip"""
    video = await db.get(Video, video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video clip not found")

    detections_count = await db.scalar(
        select(func.count()).select_from(Detection).where(Detection.video_id == video_id)
    ) or 0
    tracks_count = await db.scalar(
        select(func.count()).select_from(Track).where(Track.video_id == video_id)
    ) or 0
    risk_predictions_count = await db.scalar(
        select(func.count()).select_from(RiskPrediction).where(RiskPrediction.video_id == video_id)
    ) or 0
    max_risk_score = await db.scalar(
        select(func.max(RiskPrediction.risk_score)).where(RiskPrediction.video_id == video_id)
    ) or 0.0
    critical_events_count = await db.scalar(
        select(func.count()).select_from(RiskEvent).where(
            RiskEvent.video_id == video_id,
            RiskEvent.risk_level == "CRITICAL"
        )
    ) or 0

    return VideoDetailResponse(
        id=video.id,
        filename=video.filename,
        duration_sec=video.duration_sec,
        fps=video.fps,
        total_frames=video.total_frames,
        status=video.status,
        uploaded_at=video.uploaded_at,
        processed_at=video.processed_at,
        detections_count=detections_count,
        tracks_count=tracks_count,
        risk_predictions_count=risk_predictions_count,
        max_risk_score=float(max_risk_score),
        critical_events_count=critical_events_count,
    )


@router.get("/{video_id}/stream")
async def stream_video(video_id: int, db: AsyncSession = Depends(get_db)):
    """Stream the raw video file for playback in the Video Analysis Studio"""
    video = await db.get(Video, video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video clip not found")
    if not video.filepath or not os.path.exists(video.filepath):
        raise HTTPException(status_code=404, detail="Video file not found on disk")
    return FileResponse(video.filepath, media_type="video/mp4", filename=video.filename)


@router.post("/upload", response_model=VideoResponse)
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db)
):
    """Upload a dashcam / CCTV video clip, persist metadata, and trigger ML inference"""
    content = await file.read()
    safe_name = os.path.basename(file.filename or f"upload_{int(datetime.now(timezone.utc).timestamp())}.mp4")
    storage_dir = os.path.join(settings.DATA_DIR, "raw", "uploads")
    filepath = VideoService(storage_dir=storage_dir).save_upload(safe_name, content)

    fps = 30.0
    total_frames = 0
    width = 1920
    height = 1080
    duration_sec = None

    try:
        import cv2
        cap = cv2.VideoCapture(filepath)
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
            if fps > 0 and total_frames > 0:
                duration_sec = round(total_frames / fps, 2)
        cap.release()
    except Exception:
        pass

    video = Video(
        filename=safe_name,
        filepath=filepath,
        duration_sec=duration_sec,
        fps=fps,
        width=width,
        height=height,
        total_frames=total_frames,
        status="uploaded",
        uploaded_at=datetime.now(timezone.utc).replace(tzinfo=None),
    )
    db.add(video)
    await db.commit()
    await db.refresh(video)

    background_tasks.add_task(run_video_inference_task, video.id)
    return video


@router.get("/{video_id}/predictions", response_model=List[RiskPredictionSchema])
async def get_video_risk_timeline(video_id: int, db: AsyncSession = Depends(get_db)):
    """Get continuous frame-by-frame risk predictions and surrogate metrics from the database"""
    video = await db.get(Video, video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video clip not found")

    result = await db.execute(
        select(RiskPrediction)
        .where(RiskPrediction.video_id == video_id)
        .order_by(RiskPrediction.frame_number.asc())
    )
    rows = result.scalars().all()
    fps = video.fps or 30.0

    return [
        RiskPredictionSchema(
            frame_number=row.frame_number,
            timestamp_sec=round(row.frame_number / fps, 2),
            horizon_ms=row.horizon_ms,
            risk_score=row.risk_score,
            risk_level=row.risk_level,
            confidence=row.confidence,
            contributing_factors=row.factors_json,
        )
        for row in rows
    ]


@router.get("/{video_id}/detections", response_model=List[DetectionSchema])
async def get_video_detections(video_id: int, db: AsyncSession = Depends(get_db)):
    """Get stored YOLOv8 object detections for a video clip"""
    video = await db.get(Video, video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video clip not found")

    result = await db.execute(
        select(Detection)
        .where(Detection.video_id == video_id)
        .order_by(Detection.frame_number.asc())
    )
    rows = result.scalars().all()
    return [
        DetectionSchema(
            frame_number=row.frame_number,
            track_id=row.track_id,
            class_name=row.class_name,
            confidence=row.confidence,
            bbox=[row.bbox_x1, row.bbox_y1, row.bbox_x2, row.bbox_y2],
        )
        for row in rows
    ]
