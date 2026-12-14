from fastapi import APIRouter
from app.api.auth import router as auth_router
from app.api.videos import router as videos_router
from app.api.events import router as events_router
from app.api.analytics import router as analytics_router
from app.api.risk_map import router as risk_map_router

api_router = APIRouter(prefix="/api")
api_router.include_router(auth_router, prefix="/auth", tags=["Authentication"])
api_router.include_router(videos_router, prefix="/videos", tags=["Videos & Analysis"])
api_router.include_router(events_router, prefix="/events", tags=["Risk Events"])
api_router.include_router(analytics_router, prefix="/analytics", tags=["Analytics"])
api_router.include_router(risk_map_router, prefix="/risk-map", tags=["GIS Risk Mapping"])
