import asyncio
from app.workers.celery_app import celery_app
from app.services.pipeline_runner import run_video_inference_task


@celery_app.task(name="tasks.process_video_pipeline")
def process_video_pipeline(video_id: int, filepath: str) -> dict:
    """Background worker executing frame extraction, detection, tracking, and ML risk inference."""
    asyncio.run(run_video_inference_task(video_id))
    return {"video_id": video_id, "filepath": filepath, "status": "completed"}
