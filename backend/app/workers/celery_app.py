from app.config import settings

try:
    from celery import Celery
except ImportError:
    class _FallbackConf(dict):
        pass

    class Celery:  # type: ignore[no-redef]
        """Lightweight fallback when Celery is not installed in local dev."""

        def __init__(self, *args, **kwargs):
            self.conf = _FallbackConf()

        def task(self, *args, **kwargs):
            def decorator(fn):
                return fn
            return decorator


celery_app = Celery(
    "safesight_workers",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
)
