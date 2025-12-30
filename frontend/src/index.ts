// Edge AI Commons UI Components
// Export all components for use in other projects

// Components
export { VideoPlayer } from './components/VideoPlayer'
export { MetricsCard } from './components/MetricsCard'
export { BoundingBoxOverlay } from './components/BoundingBoxOverlay'
export { DataTable } from './components/DataTable'
export { StatusBadge } from './components/StatusBadge'
export { LoadingSpinner } from './components/LoadingSpinner'

// Hooks
export { useWebSocket } from './hooks/useWebSocket'
export { useVideoStream } from './hooks/useVideoStream'
export { useMetrics } from './hooks/useMetrics'

// Types
export type {
  Detection,
  BoundingBox,
  VideoStreamConfig,
  MetricsData,
  WebSocketMessage,
  TableColumn,
  TableRow,
} from './types'

// Utils
export { formatFPS, formatLatency, formatPercentage } from './utils/format'
export { cn } from './utils/cn'
