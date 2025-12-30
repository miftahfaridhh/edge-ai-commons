import { useState, useEffect, useRef, useCallback } from 'react'
import type { WebSocketMessage } from '../types'

export type WebSocketStatus = 'connecting' | 'connected' | 'disconnected' | 'error'

export interface UseWebSocketOptions {
  /** WebSocket URL */
  url: string
  /** Auto-connect on mount */
  autoConnect?: boolean
  /** Reconnect on disconnect */
  reconnect?: boolean
  /** Reconnect interval in ms */
  reconnectInterval?: number
  /** Max reconnect attempts */
  maxReconnectAttempts?: number
  /** Binary type for WebSocket */
  binaryType?: BinaryType
  /** Callback when connected */
  onConnect?: () => void
  /** Callback when disconnected */
  onDisconnect?: () => void
  /** Callback when error occurs */
  onError?: (error: Event) => void
  /** Callback when message received */
  onMessage?: (message: WebSocketMessage | Blob) => void
}

export interface UseWebSocketReturn {
  /** Current connection status */
  status: WebSocketStatus
  /** Last received message */
  lastMessage: WebSocketMessage | Blob | null
  /** Send a message */
  send: (data: string | ArrayBuffer | Blob) => void
  /** Send JSON message */
  sendJson: <T>(type: string, data: T) => void
  /** Connect to WebSocket */
  connect: () => void
  /** Disconnect from WebSocket */
  disconnect: () => void
  /** Reconnect */
  reconnect: () => void
}

export function useWebSocket({
  url,
  autoConnect = true,
  reconnect: shouldReconnect = true,
  reconnectInterval = 3000,
  maxReconnectAttempts = 5,
  binaryType = 'blob',
  onConnect,
  onDisconnect,
  onError,
  onMessage,
}: UseWebSocketOptions): UseWebSocketReturn {
  const [status, setStatus] = useState<WebSocketStatus>('disconnected')
  const [lastMessage, setLastMessage] = useState<WebSocketMessage | Blob | null>(null)

  const wsRef = useRef<WebSocket | null>(null)
  const reconnectAttemptsRef = useRef(0)
  const reconnectTimeoutRef = useRef<NodeJS.Timeout | null>(null)

  // Clear reconnect timeout
  const clearReconnectTimeout = useCallback(() => {
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current)
      reconnectTimeoutRef.current = null
    }
  }, [])

  // Disconnect function
  const disconnect = useCallback(() => {
    clearReconnectTimeout()
    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }
    setStatus('disconnected')
  }, [clearReconnectTimeout])

  // Connect function
  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      return
    }

    setStatus('connecting')
    const ws = new WebSocket(url)
    ws.binaryType = binaryType
    wsRef.current = ws

    ws.onopen = () => {
      setStatus('connected')
      reconnectAttemptsRef.current = 0
      onConnect?.()
    }

    ws.onclose = () => {
      setStatus('disconnected')
      onDisconnect?.()

      // Auto-reconnect
      if (shouldReconnect && reconnectAttemptsRef.current < maxReconnectAttempts) {
        reconnectAttemptsRef.current++
        reconnectTimeoutRef.current = setTimeout(() => {
          connect()
        }, reconnectInterval)
      }
    }

    ws.onerror = (error) => {
      setStatus('error')
      onError?.(error)
    }

    ws.onmessage = (event) => {
      if (event.data instanceof Blob) {
        setLastMessage(event.data)
        onMessage?.(event.data)
      } else {
        try {
          const message = JSON.parse(event.data) as WebSocketMessage
          setLastMessage(message)
          onMessage?.(message)
        } catch {
          // Not JSON, treat as raw message
          setLastMessage({ type: 'raw', data: event.data } as WebSocketMessage)
        }
      }
    }
  }, [url, binaryType, shouldReconnect, reconnectInterval, maxReconnectAttempts, onConnect, onDisconnect, onError, onMessage])

  // Reconnect function
  const reconnectFn = useCallback(() => {
    disconnect()
    reconnectAttemptsRef.current = 0
    connect()
  }, [disconnect, connect])

  // Send message
  const send = useCallback((data: string | ArrayBuffer | Blob) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(data)
    }
  }, [])

  // Send JSON message
  const sendJson = useCallback(<T,>(type: string, data: T) => {
    const message: WebSocketMessage<T> = {
      type,
      data,
      timestamp: Date.now(),
    }
    send(JSON.stringify(message))
  }, [send])

  // Auto-connect on mount
  useEffect(() => {
    if (autoConnect) {
      connect()
    }

    return () => {
      disconnect()
    }
  }, [autoConnect, connect, disconnect])

  return {
    status,
    lastMessage,
    send,
    sendJson,
    connect,
    disconnect,
    reconnect: reconnectFn,
  }
}

export default useWebSocket
