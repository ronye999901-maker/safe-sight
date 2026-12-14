from fastapi import APIRouter, Depends
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.models import Video, RiskEvent, RiskPrediction, TrajectoryFeature, ModelRun
from app.schemas.schemas import AnalyticsSummarySchema, ModelEvaluationSchema

router = APIRouter()


@router.get("/summary", response_model=AnalyticsSummarySchema)
async def get_analytics_summary(db: AsyncSession = Depends(get_db)):
    """Compute system-wide safety metrics and near-miss statistics from the database"""
    total_videos = await db.scalar(select(func.count()).select_from(Video)) or 0
    total_events = await db.scalar(select(func.count()).select_from(RiskEvent)) or 0
    resolved_events = await db.scalar(
        select(func.count()).select_from(RiskEvent).where(RiskEvent.resolved.is_(True))
    ) or 0
    avg_ttc_val = await db.scalar(
        select(func.avg(TrajectoryFeature.ttc_seconds)).where(TrajectoryFeature.ttc_seconds.is_not(None))
    )
    avg_system_ttc = round(float(avg_ttc_val), 2) if avg_ttc_val is not None else 0.0

    # Risk level distribution across stored predictions
    dist_rows = await db.execute(
        select(RiskPrediction.risk_level, func.count()).group_by(RiskPrediction.risk_level)
    )
    risk_distribution = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
    for level, count in dist_rows.all():
        if level in risk_distribution:
            risk_distribution[level] = int(count)

    # Bucket risk events into 4-hour intervals
    events = (await db.execute(select(RiskEvent))).scalars().all()
    buckets = {f"{h:02d}:00": {"hour": f"{h:02d}:00", "count": 0, "critical": 0} for h in range(0, 24, 4)}
    for ev in events:
        if ev.timestamp:
            bucket_hour = f"{(ev.timestamp.hour // 4) * 4:02d}:00"
            buckets[bucket_hour]["count"] += 1
            if ev.risk_level == "CRITICAL":
                buckets[bucket_hour]["critical"] += 1

    return AnalyticsSummarySchema(
        total_videos_analyzed=int(total_videos),
        total_near_misses_detected=int(total_events),
        total_collisions_prevented=int(resolved_events),
        avg_system_ttc=avg_system_ttc,
        risk_distribution=risk_distribution,
        hourly_trends=list(buckets.values()),
    )


@router.get("/models/benchmark", response_model=list[ModelEvaluationSchema])
async def get_model_benchmarks(db: AsyncSession = Depends(get_db)):
    """Retrieve evaluation benchmark metrics stored in ModelRun records"""
    result = await db.execute(select(ModelRun).order_by(ModelRun.id.asc()))
    runs = result.scalars().all()
    benchmarks = []
    for run in runs:
        m = run.metrics_json or {}
        benchmarks.append(ModelEvaluationSchema(
            model_name=m.get("model_name", run.model_name),
            accuracy=float(m.get("accuracy", 0.0)),
            precision=float(m.get("precision", 0.0)),
            recall=float(m.get("recall", 0.0)),
            f1_score=float(m.get("f1_score", 0.0)),
            auc_roc=float(m.get("auc_roc", 0.0)),
            avg_ttc_error=float(m.get("avg_ttc_error", 0.0)),
            latency_ms=float(m.get("latency_ms", 0.0)),
        ))
    return benchmarks
