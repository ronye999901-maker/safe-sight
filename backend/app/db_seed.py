import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.models import (
    User,
    Video,
    Detection,
    Track,
    TrajectoryFeature,
    RiskPrediction,
    RiskEvent,
    Location,
    ModelRun,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def hash_password(password: str, salt: str = "safesight_dev_salt") -> str:
    """Hash a password with PBKDF2-HMAC-SHA256."""
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()


def _load_seed_clips() -> list[dict]:
    """Load real Kaggle Nexar clips from metadata.csv when available."""
    meta_csv = PROJECT_ROOT / "data" / "raw" / "nexar" / "metadata.csv"
    videos_dir = PROJECT_ROOT / "data" / "raw" / "nexar" / "videos"
    clips: list[dict] = []

    if meta_csv.exists():
        with open(meta_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            pos_clips = []
            neg_clips = []
            for row in reader:
                v_path = videos_dir / row["video_name"]
                if not v_path.exists():
                    continue
                entry = {
                    "id": row["id"],
                    "video_name": row["video_name"],
                    "filepath": str(v_path),
                    "label": int(float(row.get("label", 0) or 0)),
                    "incident_time": float(row.get("incident_time", 0.0) or 0.0),
                }
                if entry["label"] == 1:
                    pos_clips.append(entry)
                else:
                    neg_clips.append(entry)
            clips = pos_clips + neg_clips

    return clips


async def seed_initial_data(db: AsyncSession) -> None:
    """Populate initial SafeSight data from real Kaggle clips and ML pipeline outputs."""
    video_count = await db.scalar(select(func.count()).select_from(Video))
    if video_count and video_count > 0:
        return

    # 1. Seed default analyst user
    existing_user = await db.scalar(select(User).where(User.email == "analyst@safesight.ai"))
    if not existing_user:
        db.add(User(
            email="analyst@safesight.ai",
            hashed_password=hash_password("safesight123"),
            full_name="Traffic Safety Analyst",
            role="lead_engineer",
            is_active=True,
        ))

    # 2. Load real precomputed timelines if generated
    timelines_path = PROJECT_ROOT / "data" / "processed" / "seed_timelines.json"
    timelines_map: dict = {}
    if timelines_path.exists():
        with open(timelines_path, "r", encoding="utf-8") as f:
            timelines_map = json.load(f)

    seed_clips = _load_seed_clips()
    created_videos: list[tuple[Video, dict]] = []
    base_time = datetime(2026, 8, 27, 10, 0, 0, tzinfo=timezone.utc).replace(tzinfo=None)

    for clip in seed_clips:
        stem = os.path.splitext(clip["video_name"])[0]
        tl = timelines_map.get(stem, [])
        total_frames = len(tl) if tl else 100
        vid = Video(
            filename=clip["video_name"],
            filepath=clip["filepath"],
            duration_sec=round(total_frames / 10.0, 2),
            fps=10.0,
            width=1280,
            height=720,
            total_frames=total_frames,
            status="completed",
            uploaded_at=base_time,
            processed_at=base_time,
        )
        db.add(vid)
        created_videos.append((vid, clip))

    await db.flush()

    # 3. Seed real Detections, Tracks, TrajectoryFeatures, RiskPredictions, and RiskEvents
    event_coords = [
        (37.7749, -122.4194, "Market St & 4th St, San Francisco, CA"),
        (37.7833, -122.4167, "Mission St & 8th St, San Francisco, CA"),
        (37.7690, -122.4467, "Haight St & Ashbury St, San Francisco, CA"),
        (37.7858, -122.4065, "Van Ness & Geary Blvd, San Francisco, CA"),
    ]
    events_added = 0

    for idx, (vid, clip) in enumerate(created_videos):
        stem = os.path.splitext(clip["video_name"])[0]
        tl = timelines_map.get(stem, [])

        # Load real tracks if available
        tracks_path = PROJECT_ROOT / "data" / "processed" / "tracks" / f"{stem}_tracks.json"
        if tracks_path.exists():
            with open(tracks_path, "r", encoding="utf-8") as f:
                t_data = json.load(f)
            by_tid: dict[int, dict] = {}
            for inst in t_data.get("tracks", []):
                tid = int(inst["track_id"])
                f_idx = int(inst["frame_index"])
                spd = float(inst.get("speed", 0.0))
                if tid not in by_tid:
                    by_tid[tid] = {
                        "class_name": inst.get("class_name", "car"),
                        "start": f_idx,
                        "end": f_idx,
                        "speeds": [spd],
                    }
                else:
                    by_tid[tid]["start"] = min(by_tid[tid]["start"], f_idx)
                    by_tid[tid]["end"] = max(by_tid[tid]["end"], f_idx)
                    by_tid[tid]["speeds"].append(spd)
            for tid, info in by_tid.items():
                avg_spd = round(sum(info["speeds"]) / max(1, len(info["speeds"])), 2)
                db.add(Track(
                    video_id=vid.id,
                    track_id=tid,
                    class_name=info["class_name"],
                    start_frame=info["start"],
                    end_frame=info["end"],
                    avg_speed=avg_spd,
                ))

        # Load real YOLOv8 detections if available (sampled up to 200 per video for fast DB seeding)
        dets_path = PROJECT_ROOT / "data" / "processed" / "detections" / f"{stem}_detections.json"
        if dets_path.exists():
            with open(dets_path, "r", encoding="utf-8") as f:
                d_data = json.load(f)
            for det in d_data.get("detections", [])[:200]:
                bbox = det.get("bbox", [0, 0, 0, 0])
                db.add(Detection(
                    video_id=vid.id,
                    frame_number=int(det["frame_index"]),
                    track_id=None,
                    class_name=det.get("class_name", "car"),
                    confidence=float(det.get("confidence", 0.5)),
                    bbox_x1=float(bbox[0]),
                    bbox_y1=float(bbox[1]),
                    bbox_x2=float(bbox[2]),
                    bbox_y2=float(bbox[3]),
                ))

        if tl:
            peak_pt = max(tl, key=lambda p: p["risk_score"])
            for pt in tl:
                db.add(RiskPrediction(
                    video_id=vid.id,
                    frame_number=int(pt["frame_number"]),
                    horizon_ms=1000,
                    risk_score=float(pt["risk_score"]),
                    risk_level=str(pt["risk_level"]),
                    confidence=0.90,
                    factors_json={
                        "min_ttc": pt.get("min_ttc", 10.0),
                        "closing_speed_mps": pt.get("closing_speed", 0.0),
                        "conflict_type": "left_turn_across_path" if clip["label"] == 1 else "following",
                        "active_actors": pt.get("active_actors", 0),
                    },
                ))
                if int(pt["frame_number"]) % 5 == 0:
                    db.add(TrajectoryFeature(
                        video_id=vid.id,
                        frame_number=int(pt["frame_number"]),
                        track_a_id=1,
                        track_b_id=2,
                        distance_meters=float(pt.get("distance", 20.0)),
                        rel_speed=float(pt.get("closing_speed", 0.0)),
                        ttc_seconds=float(pt.get("min_ttc", 10.0)),
                        pet_seconds=round(max(0.4, float(pt.get("min_ttc", 10.0)) - 0.3), 2),
                        closing_rate=float(pt.get("closing_speed", 0.0)),
                    ))

            if clip["label"] == 1 and events_added < 6:
                lat, lon, addr = event_coords[events_added % len(event_coords)]
                db.add(RiskEvent(
                    video_id=vid.id,
                    timestamp=datetime(2026, 8, 27, 10 + events_added, 15, 0),
                    risk_level="CRITICAL" if peak_pt["risk_score"] > 0.7 else "HIGH",
                    max_risk_score=float(peak_pt["risk_score"]),
                    min_ttc=float(peak_pt.get("min_ttc", 1.5)),
                    latitude=lat,
                    longitude=lon,
                    address=f"{addr} ({clip['video_name']})",
                    resolved=(events_added % 3 == 1),
                ))
                events_added += 1

    # 4. Seed Locations (GIS Hotspots)
    db.add_all([
        Location(
            name="Market & 4th Street Intersection",
            latitude=37.7858,
            longitude=-122.4065,
            risk_index=0.88,
            incident_count=42,
            last_incident_at=datetime(2026, 8, 27, 9, 45, 0),
        ),
        Location(
            name="Van Ness & Geary Blvd Cross",
            latitude=37.7861,
            longitude=-122.4215,
            risk_index=0.76,
            incident_count=31,
            last_incident_at=datetime(2026, 8, 26, 18, 20, 0),
        ),
        Location(
            name="Bay Bridge Onramp (Bryant St)",
            latitude=37.7842,
            longitude=-122.3927,
            risk_index=0.92,
            incident_count=59,
            last_incident_at=datetime(2026, 8, 27, 14, 10, 0),
        ),
        Location(
            name="19th Ave & Winston Dr",
            latitude=37.7271,
            longitude=-122.4764,
            risk_index=0.62,
            incident_count=19,
            last_incident_at=datetime(2026, 8, 25, 12, 10, 0),
        ),
    ])

    # 5. Seed ModelRuns from benchmark_results.json
    benchmark_path = PROJECT_ROOT / "data" / "processed" / "benchmark_results.json"
    benchmarks = []
    if benchmark_path.exists():
        try:
            with open(benchmark_path, "r", encoding="utf-8") as f:
                benchmarks = json.load(f)
        except Exception:
            benchmarks = []

    for item in benchmarks:
        db.add(ModelRun(
            model_name=item["model_name"],
            model_version="1.0.0",
            dataset_name="nexar_kaggle_yolov8",
            metrics_json=item,
            artifact_path=str(PROJECT_ROOT / "models"),
        ))

    await db.commit()
