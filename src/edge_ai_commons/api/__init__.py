"""
API module - FastAPI utilities and WebSocket management.
"""

from edge_ai_commons.api.websocket_manager import (
    WebSocketManager,
    WebSocketClient,
)
from edge_ai_commons.api.base_app import (
    create_base_app,
    BaseAppConfig,
)

__all__ = [
    "WebSocketManager",
    "WebSocketClient",
    "create_base_app",
    "BaseAppConfig",
]
