import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from sqlalchemy import select
from app.config import settings
from app.database import AsyncSessionLocal
from app.models.models import Video, Detection, Track, RiskPrediction, RiskEvent, Location

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _infer_conflict_type(risk_score: float, pred_ttc: float | None, closing_speed: float) -> str:
    if pred_ttc is not None and pred_ttc <= settings.TTC_CRITICAL_THRESHOLD and closing_speed > 3.0:
        return "head_on_or_crossing_conflict"
    if risk_score > 0.6 and closing_speed > 1.5:
        return "left_turn_across_path"
    if closing_speed > 0.5:
        return "following"
    return "normal_flow"


def _run_ml_sync(filepath: str) -> dict:
    """Execute SafeSightInferencePipeline synchronously inside worker thread."""
    from ml.inference.pipeline import SafeSightInferencePipeline

    checkpoint = str(PROJECT_ROOT / "models" / "safesight_transformer_best.pt")
    scaler_path = str(PROJECT_ROOT / "models" / "feature_scaler.npz")
    yolo_weights = str(PROJECT_ROOT / "models" / "yolov8n.pt")
    pipeline = SafeSightInferencePipeline(
        model_checkpoint=checkpoint,
        scaler_path=scaler_path,
        yolo_weights=yolo_weights,
    )
    return pipeline.process_video(filepath, target_fps=10)


async def run_video_inference_task(video_id: int) -> None:
    """Run ML inference on an uploaded video and persist predictions and risk events."""
    import asyncio

    async with AsyncSessionLocal() as db:
        video = await db.get(Video, video_id)
        if not video:
            return
        video.status = "processing"
        await db.commit()
        filepath = video.filepath

    try:
        result = await asyncio.to_thread(_run_ml_sync, filepath)
        timeline = result.get("timeline", [])
        max_risk = float(result.get("max_risk_score", 0.0))

        async with AsyncSessionLocal() as db:
            video = await db.get(Video, video_id)
            if not video:
                return

            # Replace any prior predictions/detections/tracks for this video
            for model_cls in (RiskPrediction, Detection, Track):
                existing = (await db.execute(select(model_cls).where(model_cls.video_id == video_id))).scalars().all()
                for row in existing:
                    await db.delete(row)

            for trk in result.get("tracks_summary", []):
                db.add(Track(
                    video_id=video_id,
                    track_id=int(trk["track_id"]),
                    class_name=str(trk.get("class_name", "car")),
                    start_frame=int(trk.get("start_frame", 0)),
                    end_frame=int(trk.get("end_frame", 0)),
                    avg_speed=float(trk.get("avg_speed", 0.0)),
                ))

            for det in result.get("detections", []):
                bbox = det.get("bbox", [0, 0, 0, 0])
                db.add(Detection(
                    video_id=video_id,
                    frame_number=int(det["frame_index"]),
                    track_id=det.get("track_id"),
                    class_name=str(det.get("class_name", "car")),
                    confidence=float(det.get("confidence", 0.5)),
                    bbox_x1=float(bbox[0]),
                    bbox_y1=float(bbox[1]),
                    bbox_x2=float(bbox[2]),
                    bbox_y2=float(bbox[3]),
                ))

            min_ttc_seen = None
            for pt in timeline:
                pred_ttc = pt.get("predicted_ttc_sec")
                if pred_ttc is not None:
                    min_ttc_seen = pred_ttc if min_ttc_seen is None else min(min_ttc_seen, pred_ttc)

                closing_speed = float(pt.get("closing_speed_mps", 0.0))
                risk_score = float(pt["risk_score"])
                db.add(RiskPrediction(
                    video_id=video_id,
                    frame_number=int(pt["frame_number"]),
                    horizon_ms=1000,
                    risk_score=risk_score,
                    risk_level=str(pt["risk_level"]),
                    confidence=round(min(0.99, max(0.5, abs(risk_score - 0.5) * 2.0)), 2),
                    factors_json={
                        "min_ttc": pt.get("min_ttc_raw", pred_ttc),
                        "predicted_ttc": pred_ttc,
                        "closing_speed_mps": round(closing_speed, 2),
                        "conflict_type": _infer_conflict_type(risk_score, pred_ttc, closing_speed),
                        "active_actors": pt.get("active_actors", 0),
                    },
                ))

            if max_risk >= 0.6:
                primary_loc = (
                    await db.execute(select(Location).order_by(Location.risk_index.desc()))
                ).scalars().first()
                ev_lat = primary_loc.latitude if primary_loc else settings.DEFAULT_INCIDENT_LAT
                ev_lon = primary_loc.longitude if primary_loc else settings.DEFAULT_INCIDENT_LON
                ev_addr = f"{primary_loc.name} ({os.path.basename(filepath)})" if primary_loc else f"Uploaded Stream ({os.path.basename(filepath)})"

                level = "CRITICAL" if max_risk > 0.8 else "HIGH"
                db.add(RiskEvent(
                    video_id=video_id,
                    timestamp=_utc_now(),
                    risk_level=level,
                    max_risk_score=max_risk,
                    min_ttc=min_ttc_seen,
                    latitude=ev_lat,
                    longitude=ev_lon,
                    address=ev_addr,
                    resolved=False,
                ))

            video.total_frames = int(result.get("total_frames_processed", video.total_frames or 0))
            video.status = "completed"
            video.processed_at = _utc_now()
            await db.commit()
    except Exception:
        async with AsyncSessionLocal() as db:
            video = await db.get(Video, video_id)
            if video:
                video.status = "failed"
                await db.commit()
