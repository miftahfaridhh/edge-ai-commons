"""
WebSocket Manager - Manages WebSocket connections for real-time streaming.

Provides:
- Connection management with client IDs
- Topic-based subscription system
- Broadcast and targeted messaging
- Binary data streaming for video frames
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Set
import asyncio
import json
import logging
import uuid

from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)


@dataclass
class WebSocketClient:
    """Represents a connected WebSocket client.

    Attributes:
        websocket: The WebSocket connection
        client_id: Unique identifier for this client
        subscriptions: Set of topics the client is subscribed to
        metadata: Additional client metadata
    """
    websocket: WebSocket
    client_id: str
    subscriptions: Set[str] = field(default_factory=set)
    metadata: Dict[str, Any] = field(default_factory=dict)


class WebSocketManager:
    """
    Manages WebSocket connections for real-time streaming.

    Features:
    - Client connection tracking with unique IDs
    - Topic-based publish/subscribe system
    - JSON and binary message support
    - Automatic cleanup on disconnect

    Example:
        >>> manager = WebSocketManager()
        >>>
        >>> @app.websocket("/ws/{client_id}")
        >>> async def websocket_endpoint(websocket: WebSocket, client_id: str):
        ...     client = await manager.connect(websocket, client_id)
        ...     try:
        ...         while True:
        ...             data = await websocket.receive_json()
        ...             # Handle incoming messages
        ...             if data.get("subscribe"):
        ...                 await manager.subscribe(client_id, data["subscribe"])
        ...     except WebSocketDisconnect:
        ...         await manager.disconnect(client_id)
        >>>
        >>> # Broadcast from anywhere:
        >>> await manager.broadcast({"event": "detection", "data": results})
        >>> await manager.broadcast_binary(frame_bytes, topic="video")
    """

    def __init__(self):
        """Initialize WebSocket manager."""
        self.active_connections: Dict[str, WebSocketClient] = {}
        self.topic_subscribers: Dict[str, Set[str]] = {}
        self._lock = asyncio.Lock()
        self._message_handlers: Dict[str, Callable] = {}

    async def connect(
        self,
        websocket: WebSocket,
        client_id: Optional[str] = None,
        topics: Optional[Set[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> WebSocketClient:
        """Accept and register a new WebSocket connection.

        Args:
            websocket: The WebSocket connection to accept
            client_id: Optional client ID (auto-generated if not provided)
            topics: Initial topics to subscribe to
            metadata: Additional client metadata

        Returns:
            WebSocketClient instance
        """
        await websocket.accept()

        if client_id is None:
            client_id = str(uuid.uuid4())[:8]

        client = WebSocketClient(
            websocket=websocket,
            client_id=client_id,
            subscriptions=topics or set(),
            metadata=metadata or {}
        )

        async with self._lock:
            self.active_connections[client_id] = client

            # Subscribe to initial topics
            for topic in client.subscriptions:
                if topic not in self.topic_subscribers:
                    self.topic_subscribers[topic] = set()
                self.topic_subscribers[topic].add(client_id)

        logger.info(
            f"Client {client_id} connected. "
            f"Topics: {topics}, Total clients: {len(self.active_connections)}"
        )

        return client

    async def disconnect(self, client_id: str) -> None:
        """Remove a client connection.

        Args:
            client_id: ID of client to disconnect
        """
        async with self._lock:
            if client_id not in self.active_connections:
                return

            client = self.active_connections[client_id]

            # Unsubscribe from all topics
            for topic in client.subscriptions:
                if topic in self.topic_subscribers:
                    self.topic_subscribers[topic].discard(client_id)
                    if not self.topic_subscribers[topic]:
                        del self.topic_subscribers[topic]

            del self.active_connections[client_id]

        logger.info(
            f"Client {client_id} disconnected. "
            f"Total clients: {len(self.active_connections)}"
        )

    async def subscribe(self, client_id: str, topic: str) -> bool:
        """Subscribe a client to a topic.

        Args:
            client_id: Client ID
            topic: Topic to subscribe to

        Returns:
            True if successful
        """
        async with self._lock:
            if client_id not in self.active_connections:
                return False

            self.active_connections[client_id].subscriptions.add(topic)

            if topic not in self.topic_subscribers:
                self.topic_subscribers[topic] = set()
            self.topic_subscribers[topic].add(client_id)

        logger.debug(f"Client {client_id} subscribed to {topic}")
        return True

    async def unsubscribe(self, client_id: str, topic: str) -> bool:
        """Unsubscribe a client from a topic.

        Args:
            client_id: Client ID
            topic: Topic to unsubscribe from

        Returns:
            True if successful
        """
        async with self._lock:
            if client_id not in self.active_connections:
                return False

            self.active_connections[client_id].subscriptions.discard(topic)

            if topic in self.topic_subscribers:
                self.topic_subscribers[topic].discard(client_id)

        logger.debug(f"Client {client_id} unsubscribed from {topic}")
        return True

    async def send_json(
        self,
        client_id: str,
        message: Dict[str, Any]
    ) -> bool:
        """Send JSON message to a specific client.

        Args:
            client_id: Target client ID
            message: JSON-serializable message

        Returns:
            True if sent successfully
        """
        if client_id not in self.active_connections:
            return False

        try:
            client = self.active_connections[client_id]
            await client.websocket.send_json(message)
            return True
        except Exception as e:
            logger.error(f"Error sending to {client_id}: {e}")
            await self.disconnect(client_id)
            return False

    async def send_bytes(
        self,
        client_id: str,
        data: bytes
    ) -> bool:
        """Send binary data to a specific client.

        Args:
            client_id: Target client ID
            data: Binary data to send

        Returns:
            True if sent successfully
        """
        if client_id not in self.active_connections:
            return False

        try:
            client = self.active_connections[client_id]
            await client.websocket.send_bytes(data)
            return True
        except Exception as e:
            logger.error(f"Error sending bytes to {client_id}: {e}")
            await self.disconnect(client_id)
            return False

    async def broadcast(
        self,
        message: Dict[str, Any],
        topic: Optional[str] = None,
        exclude: Optional[Set[str]] = None
    ) -> int:
        """Broadcast JSON message to all clients or topic subscribers.

        Args:
            message: JSON-serializable message
            topic: Optional topic to limit broadcast
            exclude: Set of client IDs to exclude

        Returns:
            Number of clients message was sent to
        """
        exclude = exclude or set()

        if topic:
            client_ids = self.topic_subscribers.get(topic, set()).copy()
        else:
            client_ids = set(self.active_connections.keys())

        client_ids -= exclude

        sent_count = 0
        for client_id in client_ids:
            if await self.send_json(client_id, message):
                sent_count += 1

        return sent_count

    async def broadcast_bytes(
        self,
        data: bytes,
        topic: Optional[str] = None,
        exclude: Optional[Set[str]] = None
    ) -> int:
        """Broadcast binary data to all clients or topic subscribers.

        Args:
            data: Binary data to send
            topic: Optional topic to limit broadcast
            exclude: Set of client IDs to exclude

        Returns:
            Number of clients data was sent to
        """
        exclude = exclude or set()

        if topic:
            client_ids = self.topic_subscribers.get(topic, set()).copy()
        else:
            client_ids = set(self.active_connections.keys())

        client_ids -= exclude

        sent_count = 0
        for client_id in client_ids:
            if await self.send_bytes(client_id, data):
                sent_count += 1

        return sent_count

    def register_handler(
        self,
        message_type: str,
        handler: Callable[[str, Dict[str, Any]], Any]
    ) -> None:
        """Register a handler for a message type.

        Args:
            message_type: Type of message to handle
            handler: Async function(client_id, message) -> response
        """
        self._message_handlers[message_type] = handler

    async def handle_message(
        self,
        client_id: str,
        message: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Handle an incoming message from a client.

        Args:
            client_id: Source client ID
            message: Received message

        Returns:
            Optional response message
        """
        msg_type = message.get("type")
        if msg_type and msg_type in self._message_handlers:
            handler = self._message_handlers[msg_type]
            return await handler(client_id, message)

        # Built-in message handling
        if msg_type == "subscribe":
            topic = message.get("topic")
            if topic:
                await self.subscribe(client_id, topic)
                return {"type": "subscribed", "topic": topic}

        elif msg_type == "unsubscribe":
            topic = message.get("topic")
            if topic:
                await self.unsubscribe(client_id, topic)
                return {"type": "unsubscribed", "topic": topic}

        elif msg_type == "ping":
            return {"type": "pong", "timestamp": message.get("timestamp")}

        return None

    @property
    def connection_count(self) -> int:
        """Get current number of active connections."""
        return len(self.active_connections)

    def get_client(self, client_id: str) -> Optional[WebSocketClient]:
        """Get a client by ID."""
        return self.active_connections.get(client_id)

    def get_topic_subscribers(self, topic: str) -> Set[str]:
        """Get client IDs subscribed to a topic."""
        return self.topic_subscribers.get(topic, set()).copy()

    def get_stats(self) -> Dict[str, Any]:
        """Get connection statistics.

        Returns:
            Dictionary with connection stats
        """
        return {
            "total_connections": len(self.active_connections),
            "topics": {
                topic: len(subscribers)
                for topic, subscribers in self.topic_subscribers.items()
            },
            "clients": [
                {
                    "client_id": client.client_id,
                    "subscriptions": list(client.subscriptions),
                    "metadata": client.metadata
                }
                for client in self.active_connections.values()
            ]
        }


async def websocket_endpoint_handler(
    websocket: WebSocket,
    manager: WebSocketManager,
    client_id: Optional[str] = None,
    initial_topics: Optional[Set[str]] = None
):
    """
    Standard WebSocket endpoint handler.

    Usage in FastAPI:
        >>> manager = WebSocketManager()
        >>>
        >>> @app.websocket("/ws/{client_id}")
        >>> async def websocket_endpoint(websocket: WebSocket, client_id: str):
        ...     await websocket_endpoint_handler(
        ...         websocket, manager, client_id,
        ...         initial_topics={"detections", "metrics"}
        ...     )

    Args:
        websocket: WebSocket connection
        manager: WebSocket manager instance
        client_id: Optional client ID
        initial_topics: Topics to subscribe on connect
    """
    client = await manager.connect(
        websocket, client_id,
        topics=initial_topics
    )

    try:
        while True:
            # Receive message
            data = await websocket.receive_text()

            try:
                message = json.loads(data)
            except json.JSONDecodeError:
                await manager.send_json(client.client_id, {
                    "type": "error",
                    "message": "Invalid JSON"
                })
                continue

            # Handle message
            response = await manager.handle_message(client.client_id, message)

            if response:
                await manager.send_json(client.client_id, response)

    except WebSocketDisconnect:
        await manager.disconnect(client.client_id)
    except Exception as e:
        logger.error(f"WebSocket error for {client.client_id}: {e}")
        await manager.disconnect(client.client_id)
