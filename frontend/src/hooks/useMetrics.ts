import { useState, useEffect, useCallback, useRef } from 'react'
import type { MetricsData } from '../types'

export interface UseMetricsOptions {
  /** Metrics API endpoint URL */
  url: string
  /** Polling interval in ms */
  interval?: number
  /** Auto-start polling */
  autoStart?: boolean
  /** History size for charts */
  historySize?: number
  /** Callback when metrics are updated */
  onUpdate?: (metrics: MetricsData) => void
}

export interface UseMetricsReturn {
  /** Current metrics */
  metrics: MetricsData | null
  /** Metrics history for charts */
  history: MetricsData[]
  /** FPS history */
  fpsHistory: number[]
  /** Is polling active */
  isPolling: boolean
  /** Loading state */
  loading: boolean
  /** Error message */
  error: string | null
  /** Start polling */
  start: () => void
  /** Stop polling */
  stop: () => void
  /** Fetch metrics once */
  refresh: () => Promise<void>
}

const defaultMetrics: MetricsData = {
  fps: 0,
  latency: 0,
  cpuUsage: 0,
  gpuUsage: 0,
  memoryUsage: 0,
  gpuMemory: 0,
  temperature: 0,
  timestamp: Date.now(),
}

export function useMetrics({
  url,
  interval = 1000,
  autoStart = true,
  historySize = 60,
  onUpdate,
}: UseMetricsOptions): UseMetricsReturn {
  const [metrics, setMetrics] = useState<MetricsData | null>(null)
  const [history, setHistory] = useState<MetricsData[]>([])
  const [fpsHistory, setFpsHistory] = useState<number[]>([])
  const [isPolling, setIsPolling] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const intervalRef = useRef<NodeJS.Timeout | null>(null)
  const abortControllerRef = useRef<AbortController | null>(null)

  // Fetch metrics
  const fetchMetrics = useCallback(async () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
    }

    abortControllerRef.current = new AbortController()

    try {
      setLoading(true)
      setError(null)

      const response = await fetch(url, {
        signal: abortControllerRef.current.signal,
      })

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`)
      }

      const data = await response.json()

      const newMetrics: MetricsData = {
        fps: data.fps ?? 0,
        latency: data.latency ?? data.inference_time ?? 0,
        cpuUsage: data.cpu_usage ?? data.cpuUsage,
        gpuUsage: data.gpu_usage ?? data.gpuUsage,
        memoryUsage: data.memory_usage ?? data.memoryUsage,
        gpuMemory: data.gpu_memory ?? data.gpuMemory,
        temperature: data.temperature ?? data.gpu_temp,
        timestamp: Date.now(),
      }

      setMetrics(newMetrics)

      // Update history
      setHistory(prev => {
        const updated = [...prev, newMetrics]
        return updated.slice(-historySize)
      })

      // Update FPS history
      setFpsHistory(prev => {
        const updated = [...prev, newMetrics.fps]
        return updated.slice(-historySize)
      })

      onUpdate?.(newMetrics)
    } catch (err) {
      if (err instanceof Error && err.name !== 'AbortError') {
        setError(err.message)
      }
    } finally {
      setLoading(false)
    }
  }, [url, historySize, onUpdate])

  // Start polling
  const start = useCallback(() => {
    if (intervalRef.current) return

    setIsPolling(true)
    fetchMetrics()
    intervalRef.current = setInterval(fetchMetrics, interval)
  }, [fetchMetrics, interval])

  // Stop polling
  const stop = useCallback(() => {
    if (intervalRef.current) {
      clearInterval(intervalRef.current)
      intervalRef.current = null
    }
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
      abortControllerRef.current = null
    }
    setIsPolling(false)
  }, [])

  // Refresh once
  const refresh = useCallback(async () => {
    await fetchMetrics()
  }, [fetchMetrics])

  // Auto-start
  useEffect(() => {
    if (autoStart) {
      start()
    }

    return () => {
      stop()
    }
  }, [autoStart, start, stop])

  return {
    metrics,
    history,
    fpsHistory,
    isPolling,
    loading,
    error,
    start,
    stop,
    refresh,
  }
}

export default useMetrics
