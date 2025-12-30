import { useState, useEffect, useCallback, useRef } from 'react'
import type { Detection } from '../types'

export interface UseVideoStreamOptions {
  /** WebSocket URL for video stream */
  url: string
  /** Auto-connect on mount */
  autoConnect?: boolean
  /** Callback when frame is received */
  onFrame?: (frame: Blob) => void
  /** Callback when detections are received */
  onDetections?: (detections: Detection[]) => void
}

export interface UseVideoStreamReturn {
  /** Current connection status */
  status: 'connecting' | 'connected' | 'disconnected' | 'error'
  /** Current frame as object URL */
  frameUrl: string | null
  /** Current detections */
  detections: Detection[]
  /** Current FPS */
  fps: number
  /** Connect to stream */
  connect: () => void
  /** Disconnect from stream */
  disconnect: () => void
  /** Reconnect */
  reconnect: () => void
}

export function useVideoStream({
  url,
  autoConnect = true,
  onFrame,
  onDetections,
}: UseVideoStreamOptions): UseVideoStreamReturn {
  const [status, setStatus] = useState<'connecting' | 'connected' | 'disconnected' | 'error'>('disconnected')
  const [frameUrl, setFrameUrl] = useState<string | null>(null)
  const [detections, setDetections] = useState<Detection[]>([])
  const [fps, setFps] = useState(0)

  const wsRef = useRef<WebSocket | null>(null)
  const frameCountRef = useRef(0)
  const lastTimeRef = useRef(Date.now())
  const previousUrlRef = useRef<string | null>(null)

  // Calculate FPS
  useEffect(() => {
    const interval = setInterval(() => {
      const now = Date.now()
      const elapsed = (now - lastTimeRef.current) / 1000
      if (elapsed > 0) {
        setFps(Math.round(frameCountRef.current / elapsed))
      }
      frameCountRef.current = 0
      lastTimeRef.current = now
    }, 1000)

    return () => clearInterval(interval)
  }, [])

  // Cleanup previous frame URL
  useEffect(() => {
    return () => {
      if (previousUrlRef.current) {
        URL.revokeObjectURL(previousUrlRef.current)
      }
    }
  }, [])

  const disconnect = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }
    setStatus('disconnected')
  }, [])

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      return
    }

    setStatus('connecting')
    const ws = new WebSocket(url)
    ws.binaryType = 'blob'
    wsRef.current = ws

    ws.onopen = () => {
      setStatus('connected')
    }

    ws.onclose = () => {
      setStatus('disconnected')
    }

    ws.onerror = () => {
      setStatus('error')
    }

    ws.onmessage = async (event) => {
      frameCountRef.current++

      if (event.data instanceof Blob) {
        // Binary frame data
        const newUrl = URL.createObjectURL(event.data)

        // Revoke previous URL to prevent memory leak
        if (previousUrlRef.current) {
          URL.revokeObjectURL(previousUrlRef.current)
        }
        previousUrlRef.current = newUrl

        setFrameUrl(newUrl)
        onFrame?.(event.data)
      } else {
        // JSON message (likely detections or metadata)
        try {
          const message = JSON.parse(event.data)
          if (message.type === 'detections' && Array.isArray(message.data)) {
            setDetections(message.data)
            onDetections?.(message.data)
          } else if (message.type === 'frame_with_detections') {
            // Handle combined frame + detections message
            if (message.detections) {
              setDetections(message.detections)
              onDetections?.(message.detections)
            }
          }
        } catch {
          // Ignore parse errors
        }
      }
    }
  }, [url, onFrame, onDetections])

  const reconnect = useCallback(() => {
    disconnect()
    setTimeout(connect, 100)
  }, [disconnect, connect])

  // Auto-connect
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
    frameUrl,
    detections,
    fps,
    connect,
    disconnect,
    reconnect,
  }
}

export default useVideoStream
