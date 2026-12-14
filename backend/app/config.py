import os
from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SQLITE_PATH = (PROJECT_ROOT / "safesight.db").as_posix()

class Settings(BaseSettings):
    APP_NAME: str = "SafeSight Risk Analytics API"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    SECRET_KEY: str = "safesight_super_secret_dev_key_change_in_production_2026"
    
    # Server
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8000
    ALLOWED_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:8000"
    ]
    AUTH_TOKEN_TTL_SECONDS: int = 86400
    DEFAULT_INCIDENT_LAT: float = 37.7790
    DEFAULT_INCIDENT_LON: float = -122.4180
    
    # Database
    DATABASE_URL: str = f"sqlite+aiosqlite:///{DEFAULT_SQLITE_PATH}"
    SYNC_DATABASE_URL: str = f"sqlite:///{DEFAULT_SQLITE_PATH}"
    
    # Redis & Broker
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/0"
    
    # Storage
    DATA_DIR: str = "./data"
    MODELS_DIR: str = "./models"
    
    # Safety Thresholds
    TTC_CRITICAL_THRESHOLD: float = 1.5
    TTC_HIGH_THRESHOLD: float = 2.5
    TTC_MEDIUM_THRESHOLD: float = 4.0
    PET_CRITICAL_THRESHOLD: float = 1.0
    PET_HIGH_THRESHOLD: float = 2.0
    PET_MEDIUM_THRESHOLD: float = 3.5

    model_config = {
        "env_file": ".env",
        "extra": "allow"
    }

settings = Settings()
