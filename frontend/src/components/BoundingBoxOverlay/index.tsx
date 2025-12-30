import React, { useMemo } from 'react'
import { cn } from '../../utils/cn'
import type { Detection } from '../../types'

export interface BoundingBoxOverlayProps {
  /** Array of detections to display */
  detections: Detection[]
  /** Original image width for coordinate scaling */
  imageWidth: number
  /** Original image height for coordinate scaling */
  imageHeight: number
  /** Display width */
  displayWidth?: number
  /** Display height */
  displayHeight?: number
  /** Show labels */
  showLabels?: boolean
  /** Show confidence scores */
  showConfidence?: boolean
  /** Minimum confidence to display */
  minConfidence?: number
  /** Label font size */
  fontSize?: number
  /** Box stroke width */
  strokeWidth?: number
  /** Default color for boxes */
  defaultColor?: string
  /** Color map for labels */
  colorMap?: Record<string, string>
  /** Callback when detection is clicked */
  onClick?: (detection: Detection) => void
  /** Additional class names */
  className?: string
}

// Default color palette for different classes
const DEFAULT_COLORS = [
  '#ef4444', // red
  '#f97316', // orange
  '#f59e0b', // amber
  '#eab308', // yellow
  '#84cc16', // lime
  '#22c55e', // green
  '#14b8a6', // teal
  '#06b6d4', // cyan
  '#0ea5e9', // sky
  '#3b82f6', // blue
  '#6366f1', // indigo
  '#8b5cf6', // violet
  '#a855f7', // purple
  '#d946ef', // fuchsia
  '#ec4899', // pink
]

function getColorForLabel(label: string, colorMap?: Record<string, string>): string {
  if (colorMap?.[label]) return colorMap[label]

  // Generate consistent color based on label hash
  let hash = 0
  for (let i = 0; i < label.length; i++) {
    hash = label.charCodeAt(i) + ((hash << 5) - hash)
  }
  return DEFAULT_COLORS[Math.abs(hash) % DEFAULT_COLORS.length]
}

export function BoundingBoxOverlay({
  detections,
  imageWidth,
  imageHeight,
  displayWidth,
  displayHeight,
  showLabels = true,
  showConfidence = true,
  minConfidence = 0,
  fontSize = 12,
  strokeWidth = 2,
  defaultColor = '#22c55e',
  colorMap,
  onClick,
  className,
}: BoundingBoxOverlayProps) {
  // Filter detections by confidence
  const filteredDetections = useMemo(() =>
    detections.filter(d => d.confidence >= minConfidence),
    [detections, minConfidence]
  )

  // Calculate scale factors
  const scaleX = displayWidth ? displayWidth / imageWidth : 1
  const scaleY = displayHeight ? displayHeight / imageHeight : 1

  return (
    <svg
      className={cn('absolute inset-0 w-full h-full pointer-events-none', className)}
      viewBox={`0 0 ${displayWidth || imageWidth} ${displayHeight || imageHeight}`}
      preserveAspectRatio="none"
    >
      {filteredDetections.map((detection) => {
        const { bbox, label, confidence, id } = detection
        const color = detection.color || getColorForLabel(label, colorMap) || defaultColor

        // Scale coordinates
        const x1 = bbox.x1 * scaleX
        const y1 = bbox.y1 * scaleY
        const x2 = bbox.x2 * scaleX
        const y2 = bbox.y2 * scaleY
        const width = x2 - x1
        const height = y2 - y1

        // Label text
        const labelText = showConfidence
          ? `${label} ${(confidence * 100).toFixed(0)}%`
          : label

        // Label background dimensions
        const labelWidth = labelText.length * fontSize * 0.6 + 8
        const labelHeight = fontSize + 6

        return (
          <g
            key={id}
            className={onClick ? 'pointer-events-auto cursor-pointer' : ''}
            onClick={() => onClick?.(detection)}
          >
            {/* Bounding box */}
            <rect
              x={x1}
              y={y1}
              width={width}
              height={height}
              fill="none"
              stroke={color}
              strokeWidth={strokeWidth}
              className="transition-opacity"
            />

            {/* Corner accents */}
            <path
              d={`M ${x1} ${y1 + 10} L ${x1} ${y1} L ${x1 + 10} ${y1}`}
              fill="none"
              stroke={color}
              strokeWidth={strokeWidth + 1}
            />
            <path
              d={`M ${x2 - 10} ${y1} L ${x2} ${y1} L ${x2} ${y1 + 10}`}
              fill="none"
              stroke={color}
              strokeWidth={strokeWidth + 1}
            />
            <path
              d={`M ${x1} ${y2 - 10} L ${x1} ${y2} L ${x1 + 10} ${y2}`}
              fill="none"
              stroke={color}
              strokeWidth={strokeWidth + 1}
            />
            <path
              d={`M ${x2 - 10} ${y2} L ${x2} ${y2} L ${x2} ${y2 - 10}`}
              fill="none"
              stroke={color}
              strokeWidth={strokeWidth + 1}
            />

            {/* Label background */}
            {showLabels && (
              <>
                <rect
                  x={x1}
                  y={y1 - labelHeight}
                  width={labelWidth}
                  height={labelHeight}
                  fill={color}
                  rx={2}
                />
                {/* Label text */}
                <text
                  x={x1 + 4}
                  y={y1 - 4}
                  fill="white"
                  fontSize={fontSize}
                  fontFamily="system-ui, sans-serif"
                  fontWeight="500"
                >
                  {labelText}
                </text>
              </>
            )}
          </g>
        )
      })}
    </svg>
  )
}

export default BoundingBoxOverlay
