from typing import List
from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.models import Location
from app.schemas.schemas import LocationRiskSchema

router = APIRouter()


@router.get("/hotspots", response_model=List[LocationRiskSchema])
async def get_risk_hotspots(db: AsyncSession = Depends(get_db)):
    """Fetch geospatial near-miss hotspot coordinates and dynamic risk indices from the database"""
    result = await db.execute(select(Location).order_by(Location.risk_index.desc()))
    return result.scalars().all()
