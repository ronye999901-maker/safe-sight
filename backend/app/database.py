import asyncio
from weakref import WeakKeyDictionary
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import declarative_base
from sqlalchemy.pool import NullPool
from app.config import settings

_is_sqlite = settings.DATABASE_URL.startswith("sqlite")

engine_kwargs = {
    "echo": settings.DEBUG,
    "future": True,
}
if _is_sqlite:
    engine_kwargs["connect_args"] = {"check_same_thread": False}
    engine_kwargs["poolclass"] = NullPool
else:
    engine_kwargs["pool_pre_ping"] = True

# Async Engine (Default for FastAPI endpoints; works with both SQLite and PostgreSQL)
async_engine = create_async_engine(settings.DATABASE_URL, **engine_kwargs)

AsyncSessionLocal = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False
)

# Declarative Base for ORM Models
Base = declarative_base()

_db_initialized = False
_loop_locks: WeakKeyDictionary = WeakKeyDictionary()


def _get_loop_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _loop_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _loop_locks[loop] = lock
    return lock


async def ensure_db_initialized():
    """Idempotently create tables and seed initial records on first use."""
    global _db_initialized
    if _db_initialized:
        return
    async with _get_loop_lock():
        if _db_initialized:
            return
        # Import models so Base.metadata registers all tables before create_all
        import app.models.models  # noqa: F401
        async with async_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        from app.db_seed import seed_initial_data
        async with AsyncSessionLocal() as session:
            await seed_initial_data(session)

        _db_initialized = True


async def check_db_connection() -> str:
    """Verify live database connectivity with a lightweight SELECT 1 query."""
    try:
        async with async_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return "connected"
    except Exception:
        return "disconnected"


async def get_db():
    """FastAPI dependency for async database session lifecycle."""
    await ensure_db_initialized()
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()
