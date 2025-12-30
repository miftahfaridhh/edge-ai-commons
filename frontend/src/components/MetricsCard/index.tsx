import React from 'react'
import { Activity, Cpu, Thermometer, Clock, HardDrive, Gauge } from 'lucide-react'
import { cn } from '../../utils/cn'
import { formatFPS, formatLatency, formatPercentage } from '../../utils/format'
import type { MetricsData } from '../../types'

export interface MetricsCardProps {
  /** Metrics data to display */
  metrics: MetricsData
  /** Card title */
  title?: string
  /** Show mini chart for FPS history */
  showChart?: boolean
  /** FPS history for chart */
  fpsHistory?: number[]
  /** Compact mode */
  compact?: boolean
  /** Dark mode */
  dark?: boolean
  /** Additional class names */
  className?: string
}

interface MetricItemProps {
  icon: React.ReactNode
  label: string
  value: string
  color?: string
  warning?: boolean
  critical?: boolean
}

function MetricItem({ icon, label, value, color, warning, critical }: MetricItemProps) {
  return (
    <div className="flex items-center gap-2">
      <div className={cn(
        'p-1.5 rounded',
        critical ? 'bg-red-100 text-red-600' :
        warning ? 'bg-yellow-100 text-yellow-600' :
        'bg-gray-100 text-gray-600',
        color
      )}>
        {icon}
      </div>
      <div>
        <div className="text-xs text-gray-500">{label}</div>
        <div className={cn(
          'font-semibold',
          critical ? 'text-red-600' :
          warning ? 'text-yellow-600' :
          'text-gray-900'
        )}>
          {value}
        </div>
      </div>
    </div>
  )
}

function MiniChart({ data, color = '#0ea5e9' }: { data: number[]; color?: string }) {
  if (data.length < 2) return null

  const max = Math.max(...data, 30)
  const min = Math.min(...data, 0)
  const range = max - min || 1
  const height = 40
  const width = 100

  const points = data.map((value, index) => {
    const x = (index / (data.length - 1)) * width
    const y = height - ((value - min) / range) * height
    return `${x},${y}`
  }).join(' ')

  return (
    <svg width={width} height={height} className="overflow-visible">
      <polyline
        fill="none"
        stroke={color}
        strokeWidth="2"
        points={points}
      />
    </svg>
  )
}

export function MetricsCard({
  metrics,
  title = 'Performance Metrics',
  showChart = true,
  fpsHistory = [],
  compact = false,
  dark = false,
  className,
}: MetricsCardProps) {
  const isHighLatency = metrics.latency > 100
  const isLowFPS = metrics.fps < 15
  const isHighTemp = (metrics.temperature ?? 0) > 80
  const isHighGPU = (metrics.gpuUsage ?? 0) > 90
  const isHighCPU = (metrics.cpuUsage ?? 0) > 90

  if (compact) {
    return (
      <div className={cn(
        'flex items-center gap-4 px-4 py-2 rounded-lg',
        dark ? 'bg-gray-800 text-white' : 'bg-white shadow',
        className
      )}>
        <div className="flex items-center gap-1.5">
          <Activity size={14} className={isLowFPS ? 'text-yellow-500' : 'text-green-500'} />
          <span className="text-sm font-medium">{formatFPS(metrics.fps)} FPS</span>
        </div>
        <div className="flex items-center gap-1.5">
          <Clock size={14} className={isHighLatency ? 'text-yellow-500' : 'text-blue-500'} />
          <span className="text-sm font-medium">{formatLatency(metrics.latency)}</span>
        </div>
        {metrics.gpuUsage !== undefined && (
          <div className="flex items-center gap-1.5">
            <Cpu size={14} className={isHighGPU ? 'text-red-500' : 'text-purple-500'} />
            <span className="text-sm font-medium">{formatPercentage(metrics.gpuUsage)}</span>
          </div>
        )}
      </div>
    )
  }

  return (
    <div className={cn(
      'rounded-lg p-4',
      dark ? 'bg-gray-800 text-white' : 'bg-white shadow',
      className
    )}>
      <div className="flex items-center justify-between mb-4">
        <h3 className={cn(
          'font-semibold',
          dark ? 'text-white' : 'text-gray-900'
        )}>
          {title}
        </h3>
        {showChart && fpsHistory.length > 0 && (
          <MiniChart data={fpsHistory} />
        )}
      </div>

      <div className="grid grid-cols-2 gap-4">
        <MetricItem
          icon={<Activity size={16} />}
          label="FPS"
          value={formatFPS(metrics.fps)}
          warning={isLowFPS}
        />
        <MetricItem
          icon={<Clock size={16} />}
          label="Latency"
          value={formatLatency(metrics.latency)}
          warning={isHighLatency}
        />
        {metrics.cpuUsage !== undefined && (
          <MetricItem
            icon={<Cpu size={16} />}
            label="CPU"
            value={formatPercentage(metrics.cpuUsage)}
            warning={isHighCPU}
          />
        )}
        {metrics.gpuUsage !== undefined && (
          <MetricItem
            icon={<Gauge size={16} />}
            label="GPU"
            value={formatPercentage(metrics.gpuUsage)}
            warning={isHighGPU}
            critical={isHighGPU}
          />
        )}
        {metrics.memoryUsage !== undefined && (
          <MetricItem
            icon={<HardDrive size={16} />}
            label="Memory"
            value={formatPercentage(metrics.memoryUsage)}
          />
        )}
        {metrics.temperature !== undefined && (
          <MetricItem
            icon={<Thermometer size={16} />}
            label="Temp"
            value={`${metrics.temperature.toFixed(0)}°C`}
            warning={isHighTemp}
            critical={isHighTemp}
          />
        )}
      </div>
    </div>
  )
}

export default MetricsCard
