from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.api import api_router
from app.database import async_engine, ensure_db_initialized, check_db_connection
from app.schemas.schemas import HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: ensure tables exist and initial seed data is loaded
    await ensure_db_initialized()
    print(f"[START] SafeSight Backend API v{settings.APP_VERSION} initialized in {settings.ENVIRONMENT} mode.")
    yield
    # Shutdown: cleanly close DB connection pool
    await async_engine.dispose()
    print("[STOP] SafeSight Backend API shutting down.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="""
    ### SafeSight — AI-Based Traffic Near-Miss Prediction & Risk Mapping System
    Comprehensive REST API providing video processing, object detection & tracking integration,
    surrogate safety metrics (TTC, PET), temporal deep learning risk forecasting, and GIS hotspot mapping.
    """,
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routes
app.include_router(api_router)


@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """System health and live database connectivity status"""
    await ensure_db_initialized()
    db_status = await check_db_connection()
    return HealthResponse(
        status="healthy" if db_status == "connected" else "degraded",
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        services={
            "database": db_status,
            "redis": "configured",
            "ml_inference": "ready"
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=settings.BACKEND_HOST, port=settings.BACKEND_PORT, reload=settings.DEBUG)
