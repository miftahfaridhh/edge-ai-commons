// Edge AI Commons UI Types

export interface BoundingBox {
  x1: number
  y1: number
  x2: number
  y2: number
}

export interface Detection {
  id: string
  bbox: BoundingBox
  label: string
  confidence: number
  color?: string
  metadata?: Record<string, unknown>
}

export interface VideoStreamConfig {
  url: string
  width?: number
  height?: number
  fps?: number
  autoPlay?: boolean
  muted?: boolean
}

export interface MetricsData {
  fps: number
  latency: number
  cpuUsage?: number
  gpuUsage?: number
  memoryUsage?: number
  gpuMemory?: number
  temperature?: number
  timestamp: number
}

export interface WebSocketMessage<T = unknown> {
  type: string
  data: T
  timestamp?: number
}

export interface TableColumn<T = unknown> {
  key: string
  header: string
  width?: string | number
  sortable?: boolean
  render?: (value: unknown, row: T) => React.ReactNode
}

export interface TableRow {
  id: string | number
  [key: string]: unknown
}

export type StatusType = 'success' | 'warning' | 'error' | 'info' | 'idle'
