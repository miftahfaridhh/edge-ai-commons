import React, { useRef, useEffect, useState, useCallback } from 'react'
import { Play, Pause, Maximize, Camera, RefreshCw } from 'lucide-react'
import { cn } from '../../utils/cn'

export interface VideoPlayerProps {
  /** Video source URL (WebSocket, MJPEG, or video file) */
  src?: string
  /** Stream type */
  type?: 'websocket' | 'mjpeg' | 'video'
  /** Width of the player */
  width?: number | string
  /** Height of the player */
  height?: number | string
  /** Auto-play on load */
  autoPlay?: boolean
  /** Mute audio */
  muted?: boolean
  /** Show controls */
  showControls?: boolean
  /** Callback when frame is received (for WebSocket) */
  onFrame?: (frame: ImageData | Blob) => void
  /** Callback for status changes */
  onStatusChange?: (status: 'connecting' | 'connected' | 'disconnected' | 'error') => void
  /** Additional class names */
  className?: string
  /** Overlay content */
  children?: React.ReactNode
}

export function VideoPlayer({
  src,
  type = 'mjpeg',
  width = '100%',
  height = 'auto',
  autoPlay = true,
  muted = true,
  showControls = true,
  onFrame,
  onStatusChange,
  className,
  children,
}: VideoPlayerProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const imgRef = useRef<HTMLImageElement>(null)
  const wsRef = useRef<WebSocket | null>(null)

  const [isPlaying, setIsPlaying] = useState(autoPlay)
  const [isFullscreen, setIsFullscreen] = useState(false)
  const [status, setStatus] = useState<'connecting' | 'connected' | 'disconnected' | 'error'>('disconnected')
  const [fps, setFps] = useState(0)

  const frameCountRef = useRef(0)
  const lastTimeRef = useRef(Date.now())

  const updateStatus = useCallback((newStatus: typeof status) => {
    setStatus(newStatus)
    onStatusChange?.(newStatus)
  }, [onStatusChange])

  // FPS calculation
  useEffect(() => {
    const interval = setInterval(() => {
      const now = Date.now()
      const elapsed = (now - lastTimeRef.current) / 1000
      setFps(Math.round(frameCountRef.current / elapsed))
      frameCountRef.current = 0
      lastTimeRef.current = now
    }, 1000)
    return () => clearInterval(interval)
  }, [])

  // WebSocket connection
  useEffect(() => {
    if (type !== 'websocket' || !src || !isPlaying) return

    updateStatus('connecting')
    const ws = new WebSocket(src)
    ws.binaryType = 'blob'
    wsRef.current = ws

    ws.onopen = () => {
      updateStatus('connected')
    }

    ws.onmessage = async (event) => {
      frameCountRef.current++

      if (event.data instanceof Blob) {
        const url = URL.createObjectURL(event.data)
        if (imgRef.current) {
          imgRef.current.src = url
        }
        onFrame?.(event.data)
      }
    }

    ws.onerror = () => {
      updateStatus('error')
    }

    ws.onclose = () => {
      updateStatus('disconnected')
    }

    return () => {
      ws.close()
      wsRef.current = null
    }
  }, [src, type, isPlaying, onFrame, updateStatus])

  // MJPEG stream handling
  useEffect(() => {
    if (type !== 'mjpeg' || !src || !imgRef.current) return

    if (isPlaying) {
      imgRef.current.src = src
      updateStatus('connected')
    } else {
      imgRef.current.src = ''
      updateStatus('disconnected')
    }
  }, [src, type, isPlaying, updateStatus])

  const togglePlay = () => {
    if (type === 'video' && videoRef.current) {
      if (isPlaying) {
        videoRef.current.pause()
      } else {
        videoRef.current.play()
      }
    }
    setIsPlaying(!isPlaying)
  }

  const toggleFullscreen = () => {
    const container = videoRef.current?.parentElement || imgRef.current?.parentElement
    if (!container) return

    if (!document.fullscreenElement) {
      container.requestFullscreen()
      setIsFullscreen(true)
    } else {
      document.exitFullscreen()
      setIsFullscreen(false)
    }
  }

  const reconnect = () => {
    if (wsRef.current) {
      wsRef.current.close()
    }
    setIsPlaying(true)
  }

  const statusColors = {
    connecting: 'bg-yellow-500',
    connected: 'bg-green-500',
    disconnected: 'bg-gray-500',
    error: 'bg-red-500',
  }

  return (
    <div
      className={cn(
        'relative bg-black rounded-lg overflow-hidden',
        className
      )}
      style={{ width, height }}
    >
      {/* Video/Image display */}
      {type === 'video' ? (
        <video
          ref={videoRef}
          className="w-full h-full object-contain"
          autoPlay={autoPlay}
          muted={muted}
          playsInline
          src={src}
          onPlay={() => setIsPlaying(true)}
          onPause={() => setIsPlaying(false)}
        />
      ) : (
        <img
          ref={imgRef}
          className="w-full h-full object-contain"
          alt="Video stream"
        />
      )}

      {/* Canvas for WebSocket (alternative rendering) */}
      <canvas
        ref={canvasRef}
        className="hidden"
      />

      {/* Overlay content (bounding boxes, etc.) */}
      {children && (
        <div className="absolute inset-0 pointer-events-none">
          {children}
        </div>
      )}

      {/* Status indicator */}
      <div className="absolute top-2 left-2 flex items-center gap-2">
        <div className={cn('w-2 h-2 rounded-full', statusColors[status])} />
        <span className="text-white text-xs font-medium bg-black/50 px-2 py-0.5 rounded">
          {fps} FPS
        </span>
      </div>

      {/* Controls */}
      {showControls && (
        <div className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-black/70 to-transparent p-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <button
                onClick={togglePlay}
                className="p-2 text-white hover:bg-white/20 rounded-full transition-colors"
                title={isPlaying ? 'Pause' : 'Play'}
              >
                {isPlaying ? <Pause size={20} /> : <Play size={20} />}
              </button>
              {status === 'error' && (
                <button
                  onClick={reconnect}
                  className="p-2 text-white hover:bg-white/20 rounded-full transition-colors"
                  title="Reconnect"
                >
                  <RefreshCw size={20} />
                </button>
              )}
            </div>

            <div className="flex items-center gap-2">
              <Camera size={16} className="text-white/70" />
              <button
                onClick={toggleFullscreen}
                className="p-2 text-white hover:bg-white/20 rounded-full transition-colors"
                title="Fullscreen"
              >
                <Maximize size={20} />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default VideoPlayer
