"""
Base FastAPI Application - Standard configuration for Edge AI APIs.

Provides a pre-configured FastAPI application with:
- CORS middleware
- Health check endpoints
- Metrics endpoints
- Standard error handling
- OpenAPI documentation
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
from contextlib import asynccontextmanager
import logging
import time

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


@dataclass
class BaseAppConfig:
    """Configuration for base FastAPI application.

    Attributes:
        title: API title
        description: API description
        version: API version
        debug: Enable debug mode
        cors_origins: Allowed CORS origins
        cors_credentials: Allow credentials in CORS
        docs_url: OpenAPI docs URL (None to disable)
        redoc_url: ReDoc URL (None to disable)
        enable_metrics: Enable /metrics endpoint
        enable_health: Enable /health endpoint
    """
    title: str = "Edge AI API"
    description: str = "Edge AI inference API"
    version: str = "0.1.0"
    debug: bool = False
    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    cors_credentials: bool = True
    docs_url: Optional[str] = "/docs"
    redoc_url: Optional[str] = "/redoc"
    enable_metrics: bool = True
    enable_health: bool = True


def create_base_app(
    config: Optional[BaseAppConfig] = None,
    lifespan: Optional[Callable] = None,
    **kwargs
) -> FastAPI:
    """
    Create a pre-configured FastAPI application.

    Args:
        config: Application configuration
        lifespan: Optional lifespan context manager
        **kwargs: Additional FastAPI arguments

    Returns:
        Configured FastAPI application

    Example:
        >>> config = BaseAppConfig(
        ...     title="Object Detection API",
        ...     version="1.0.0"
        ... )
        >>> app = create_base_app(config)
        >>>
        >>> @app.get("/detect")
        >>> async def detect():
        ...     return {"result": "detection"}
    """
    config = config or BaseAppConfig()

    # Create app
    app = FastAPI(
        title=config.title,
        description=config.description,
        version=config.version,
        debug=config.debug,
        docs_url=config.docs_url,
        redoc_url=config.redoc_url,
        lifespan=lifespan,
        **kwargs
    )

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins,
        allow_credentials=config.cors_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Add request timing middleware
    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        start_time = time.time()
        response = await call_next(request)
        process_time = time.time() - start_time
        response.headers["X-Process-Time"] = str(process_time)
        return response

    # Add global exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "detail": str(exc) if config.debug else "An error occurred"
            }
        )

    # Add health check endpoint
    if config.enable_health:
        @app.get("/health", tags=["System"])
        async def health_check():
            """Health check endpoint."""
            return {
                "status": "healthy",
                "version": config.version,
                "service": config.title
            }

        @app.get("/ready", tags=["System"])
        async def readiness_check():
            """Readiness check endpoint."""
            return {"status": "ready"}

    # Store config in app state
    app.state.config = config

    return app


class APIRouter:
    """
    Extended router with common utilities for Edge AI APIs.

    Provides standard response formats and error handling.

    Example:
        >>> router = APIRouter(prefix="/api/v1")
        >>>
        >>> @router.get("/detect")
        >>> async def detect():
        ...     return router.success_response({"detections": []})
    """

    def __init__(self, prefix: str = "", tags: Optional[List[str]] = None):
        """Initialize router.

        Args:
            prefix: URL prefix for all routes
            tags: OpenAPI tags
        """
        from fastapi import APIRouter as FastAPIRouter
        self.router = FastAPIRouter(prefix=prefix, tags=tags or [])

    @staticmethod
    def success_response(
        data: Any,
        message: str = "Success",
        **kwargs
    ) -> Dict[str, Any]:
        """Create a standard success response.

        Args:
            data: Response data
            message: Success message
            **kwargs: Additional fields

        Returns:
            Formatted response dictionary
        """
        return {
            "success": True,
            "message": message,
            "data": data,
            **kwargs
        }

    @staticmethod
    def error_response(
        message: str,
        code: str = "ERROR",
        details: Optional[Any] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Create a standard error response.

        Args:
            message: Error message
            code: Error code
            details: Additional error details
            **kwargs: Additional fields

        Returns:
            Formatted error dictionary
        """
        response = {
            "success": False,
            "error": {
                "code": code,
                "message": message
            },
            **kwargs
        }
        if details:
            response["error"]["details"] = details
        return response

    @staticmethod
    def paginated_response(
        items: List[Any],
        total: int,
        page: int,
        page_size: int,
        **kwargs
    ) -> Dict[str, Any]:
        """Create a paginated response.

        Args:
            items: Page items
            total: Total item count
            page: Current page number
            page_size: Items per page
            **kwargs: Additional fields

        Returns:
            Formatted paginated response
        """
        total_pages = (total + page_size - 1) // page_size
        return {
            "success": True,
            "data": items,
            "pagination": {
                "total": total,
                "page": page,
                "page_size": page_size,
                "total_pages": total_pages,
                "has_next": page < total_pages,
                "has_prev": page > 1
            },
            **kwargs
        }


def create_lifespan(
    startup: Optional[Callable] = None,
    shutdown: Optional[Callable] = None
):
    """
    Create a lifespan context manager for FastAPI.

    Args:
        startup: Async function to run on startup
        shutdown: Async function to run on shutdown

    Returns:
        Lifespan context manager

    Example:
        >>> async def startup():
        ...     print("Starting up...")
        ...     app.state.model = load_model()
        >>>
        >>> async def shutdown():
        ...     print("Shutting down...")
        >>>
        >>> lifespan = create_lifespan(startup, shutdown)
        >>> app = create_base_app(lifespan=lifespan)
    """
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Startup
        if startup:
            await startup()
        yield
        # Shutdown
        if shutdown:
            await shutdown()

    return lifespan


# Standard response models for OpenAPI documentation
from pydantic import BaseModel
from typing import Generic, TypeVar

T = TypeVar("T")


class SuccessResponse(BaseModel, Generic[T]):
    """Standard success response model."""
    success: bool = True
    message: str = "Success"
    data: T


class ErrorDetail(BaseModel):
    """Error detail model."""
    code: str
    message: str
    details: Optional[Any] = None


class ErrorResponse(BaseModel):
    """Standard error response model."""
    success: bool = False
    error: ErrorDetail


class PaginationInfo(BaseModel):
    """Pagination info model."""
    total: int
    page: int
    page_size: int
    total_pages: int
    has_next: bool
    has_prev: bool


class PaginatedResponse(BaseModel, Generic[T]):
    """Paginated response model."""
    success: bool = True
    data: List[T]
    pagination: PaginationInfo


class HealthResponse(BaseModel):
    """Health check response model."""
    status: str
    version: str
    service: str
