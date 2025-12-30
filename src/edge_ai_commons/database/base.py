"""
Database Base - SQLAlchemy async database utilities.

Provides:
- Async database engine configuration
- Session management
- Base model class
"""

from dataclasses import dataclass
from typing import AsyncGenerator, Optional
from datetime import datetime
import logging

from sqlalchemy import Column, DateTime, Integer, func
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine as _create_async_engine
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlalchemy.orm import declarative_base

logger = logging.getLogger(__name__)

# Base class for all models
Base = declarative_base()


class BaseModel(Base):
    """
    Base model class with common fields.

    Provides:
    - Auto-incrementing ID
    - Created/Updated timestamps

    Example:
        >>> class User(BaseModel):
        ...     __tablename__ = "users"
        ...     name = Column(String(255))
        ...     email = Column(String(255))
    """
    __abstract__ = True

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=datetime.utcnow, server_default=func.now())
    updated_at = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        server_default=func.now()
    )


@dataclass
class DatabaseConfig:
    """Database configuration.

    Attributes:
        host: Database host
        port: Database port
        database: Database name
        username: Database username
        password: Database password
        driver: Database driver (postgresql+asyncpg, sqlite+aiosqlite)
        pool_size: Connection pool size
        max_overflow: Max overflow connections
        echo: Echo SQL statements
    """
    host: str = "localhost"
    port: int = 5432
    database: str = "edgeai"
    username: str = "edgeai"
    password: str = "edgeai"
    driver: str = "postgresql+asyncpg"
    pool_size: int = 5
    max_overflow: int = 10
    echo: bool = False

    @property
    def url(self) -> str:
        """Get database URL."""
        if self.driver.startswith("sqlite"):
            return f"{self.driver}:///{self.database}"
        return (
            f"{self.driver}://{self.username}:{self.password}"
            f"@{self.host}:{self.port}/{self.database}"
        )


def create_async_engine(config: DatabaseConfig):
    """
    Create async SQLAlchemy engine.

    Args:
        config: Database configuration

    Returns:
        AsyncEngine instance

    Example:
        >>> config = DatabaseConfig(database="myapp")
        >>> engine = create_async_engine(config)
    """
    return _create_async_engine(
        config.url,
        pool_size=config.pool_size,
        max_overflow=config.max_overflow,
        echo=config.echo,
    )


class AsyncSessionManager:
    """
    Manages async database sessions.

    Example:
        >>> config = DatabaseConfig()
        >>> manager = AsyncSessionManager(config)
        >>> await manager.initialize()
        >>>
        >>> async with manager.session() as session:
        ...     result = await session.execute(...)
    """

    def __init__(self, config: DatabaseConfig):
        """Initialize session manager.

        Args:
            config: Database configuration
        """
        self.config = config
        self.engine = None
        self._session_factory = None

    async def initialize(self) -> None:
        """Initialize database engine and create tables."""
        self.engine = create_async_engine(self.config)
        self._session_factory = async_sessionmaker(
            self.engine,
            class_=AsyncSession,
            expire_on_commit=False
        )

        # Create tables
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        logger.info(f"Database initialized: {self.config.host}:{self.config.port}")

    async def close(self) -> None:
        """Close database connections."""
        if self.engine:
            await self.engine.dispose()

    async def session(self) -> AsyncGenerator[AsyncSession, None]:
        """Get a database session.

        Yields:
            AsyncSession instance
        """
        if not self._session_factory:
            raise RuntimeError("Session manager not initialized")

        async with self._session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise
            finally:
                await session.close()


# Global session manager instance
_session_manager: Optional[AsyncSessionManager] = None


def init_database(config: DatabaseConfig) -> AsyncSessionManager:
    """
    Initialize global database session manager.

    Args:
        config: Database configuration

    Returns:
        AsyncSessionManager instance
    """
    global _session_manager
    _session_manager = AsyncSessionManager(config)
    return _session_manager


async def get_async_session() -> AsyncGenerator[AsyncSession, None]:
    """
    Get async database session (FastAPI dependency).

    Example:
        >>> from fastapi import Depends
        >>>
        >>> @app.get("/users")
        >>> async def get_users(session: AsyncSession = Depends(get_async_session)):
        ...     result = await session.execute(select(User))
        ...     return result.scalars().all()
    """
    if _session_manager is None:
        raise RuntimeError("Database not initialized. Call init_database() first.")

    async with _session_manager.session() as session:
        yield session


class BaseRepository:
    """
    Base repository class with common CRUD operations.

    Example:
        >>> class UserRepository(BaseRepository[User]):
        ...     pass
        >>>
        >>> repo = UserRepository(session)
        >>> user = await repo.get(1)
        >>> users = await repo.get_all()
    """

    def __init__(self, session: AsyncSession, model_class):
        """Initialize repository.

        Args:
            session: Database session
            model_class: SQLAlchemy model class
        """
        self.session = session
        self.model_class = model_class

    async def get(self, id: int):
        """Get entity by ID."""
        from sqlalchemy import select
        result = await self.session.execute(
            select(self.model_class).where(self.model_class.id == id)
        )
        return result.scalar_one_or_none()

    async def get_all(self, limit: int = 100, offset: int = 0):
        """Get all entities with pagination."""
        from sqlalchemy import select
        result = await self.session.execute(
            select(self.model_class).limit(limit).offset(offset)
        )
        return result.scalars().all()

    async def create(self, **kwargs):
        """Create new entity."""
        entity = self.model_class(**kwargs)
        self.session.add(entity)
        await self.session.flush()
        await self.session.refresh(entity)
        return entity

    async def update(self, id: int, **kwargs):
        """Update entity."""
        from sqlalchemy import update
        await self.session.execute(
            update(self.model_class)
            .where(self.model_class.id == id)
            .values(**kwargs)
        )
        return await self.get(id)

    async def delete(self, id: int) -> bool:
        """Delete entity by ID."""
        from sqlalchemy import delete
        result = await self.session.execute(
            delete(self.model_class).where(self.model_class.id == id)
        )
        return result.rowcount > 0

    async def count(self) -> int:
        """Get total count."""
        from sqlalchemy import select, func
        result = await self.session.execute(
            select(func.count()).select_from(self.model_class)
        )
        return result.scalar() or 0
