from typing import List
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.models import RiskEvent
from app.schemas.schemas import RiskEventSchema

router = APIRouter()


@router.get("/", response_model=List[RiskEventSchema])
async def list_risk_events(db: AsyncSession = Depends(get_db)):
    """Fetch all detected high-risk near-miss incidents and collision alerts from the database"""
    result = await db.execute(select(RiskEvent).order_by(RiskEvent.timestamp.desc()))
    return result.scalars().all()


@router.patch("/{event_id}/resolve", response_model=RiskEventSchema)
async def resolve_risk_event(event_id: int, resolved: bool = True, db: AsyncSession = Depends(get_db)):
    """Mark a near-miss risk event as resolved or unresolved"""
    event = await db.get(RiskEvent, event_id)
    if not event:
        raise HTTPException(status_code=404, detail="Risk event not found")
    event.resolved = resolved
    await db.commit()
    await db.refresh(event)
    return event
