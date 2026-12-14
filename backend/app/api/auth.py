import base64
import hashlib
import hmac
import json
import time
from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.db_seed import hash_password
from app.models.models import User

router = APIRouter()


class LoginRequest(BaseModel):
    email: str
    password: str


class AuthToken(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: dict


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def create_signed_token(user_id: int, role: str) -> str:
    """Create an HMAC-SHA256 signed bearer token with expiration."""
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload = _b64url_encode(json.dumps({
        "sub": user_id,
        "role": role,
        "exp": int(time.time()) + settings.AUTH_TOKEN_TTL_SECONDS,
    }, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = hmac.new(settings.SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url_encode(sig)}"


def verify_signed_token(token: str) -> dict:
    """Verify HMAC-SHA256 signature and expiration on a bearer token."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed token")
    header, payload, sig_b64 = parts
    signing_input = f"{header}.{payload}".encode("ascii")
    expected_sig = hmac.new(settings.SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
    actual_sig = _b64url_decode(sig_b64)
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("Invalid token signature")
    claims = json.loads(_b64url_decode(payload).decode("utf-8"))
    if int(claims.get("exp", 0)) < int(time.time()):
        raise ValueError("Token expired")
    return claims


@router.post("/login", response_model=AuthToken)
async def login(credentials: LoginRequest, db: AsyncSession = Depends(get_db)):
    """Authenticate user against the database User table"""
    result = await db.execute(select(User).where(User.email == credentials.email))
    user = result.scalar_one_or_none()

    if not user or not user.is_active or user.hashed_password != hash_password(credentials.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password"
        )

    return AuthToken(
        access_token=create_signed_token(user.id, user.role),
        token_type="bearer",
        user={
            "id": user.id,
            "email": user.email,
            "full_name": user.full_name,
            "role": user.role,
        }
    )


@router.get("/me")
async def get_current_user(
    authorization: str | None = Header(default=None),
    db: AsyncSession = Depends(get_db)
):
    """Validate signed bearer token and return the authenticated User record"""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    token = authorization.removeprefix("Bearer ").strip()
    try:
        claims = verify_signed_token(token)
        user_id = int(claims["sub"])
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")

    user = await db.get(User, user_id)
    if not user or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")

    return {
        "id": user.id,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role,
    }
