/**
 * Format FPS value for display
 */
export function formatFPS(fps: number): string {
  return fps.toFixed(1)
}

/**
 * Format latency value in milliseconds
 */
export function formatLatency(latency: number): string {
  if (latency < 1) {
    return `${(latency * 1000).toFixed(0)} μs`
  }
  if (latency < 1000) {
    return `${latency.toFixed(1)} ms`
  }
  return `${(latency / 1000).toFixed(2)} s`
}

/**
 * Format percentage value
 */
export function formatPercentage(value: number, decimals: number = 1): string {
  return `${value.toFixed(decimals)}%`
}

/**
 * Format bytes to human readable string
 */
export function formatBytes(bytes: number): string {
  if (bytes === 0) return '0 B'
  const k = 1024
  const sizes = ['B', 'KB', 'MB', 'GB', 'TB']
  const i = Math.floor(Math.log(bytes) / Math.log(k))
  return `${(bytes / Math.pow(k, i)).toFixed(1)} ${sizes[i]}`
}

/**
 * Format timestamp to locale string
 */
export function formatTimestamp(timestamp: number): string {
  return new Date(timestamp).toLocaleTimeString()
}

/**
 * Format duration in seconds to human readable
 */
export function formatDuration(seconds: number): string {
  const h = Math.floor(seconds / 3600)
  const m = Math.floor((seconds % 3600) / 60)
  const s = Math.floor(seconds % 60)

  if (h > 0) {
    return `${h}:${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`
  }
  return `${m}:${s.toString().padStart(2, '0')}`
}
