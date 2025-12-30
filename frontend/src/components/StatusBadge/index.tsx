import React from 'react'
import { CheckCircle, AlertCircle, XCircle, Info, Circle } from 'lucide-react'
import { cn } from '../../utils/cn'
import type { StatusType } from '../../types'

export interface StatusBadgeProps {
  /** Status type */
  status: StatusType
  /** Badge label */
  label?: string
  /** Show icon */
  showIcon?: boolean
  /** Size variant */
  size?: 'sm' | 'md' | 'lg'
  /** Pulsing animation for active states */
  pulse?: boolean
  /** Additional class names */
  className?: string
}

const statusConfig: Record<StatusType, {
  icon: React.ElementType
  bgColor: string
  textColor: string
  dotColor: string
}> = {
  success: {
    icon: CheckCircle,
    bgColor: 'bg-green-100',
    textColor: 'text-green-700',
    dotColor: 'bg-green-500',
  },
  warning: {
    icon: AlertCircle,
    bgColor: 'bg-yellow-100',
    textColor: 'text-yellow-700',
    dotColor: 'bg-yellow-500',
  },
  error: {
    icon: XCircle,
    bgColor: 'bg-red-100',
    textColor: 'text-red-700',
    dotColor: 'bg-red-500',
  },
  info: {
    icon: Info,
    bgColor: 'bg-blue-100',
    textColor: 'text-blue-700',
    dotColor: 'bg-blue-500',
  },
  idle: {
    icon: Circle,
    bgColor: 'bg-gray-100',
    textColor: 'text-gray-700',
    dotColor: 'bg-gray-400',
  },
}

const sizeConfig = {
  sm: {
    padding: 'px-2 py-0.5',
    text: 'text-xs',
    icon: 12,
    dot: 'w-1.5 h-1.5',
  },
  md: {
    padding: 'px-2.5 py-1',
    text: 'text-sm',
    icon: 14,
    dot: 'w-2 h-2',
  },
  lg: {
    padding: 'px-3 py-1.5',
    text: 'text-base',
    icon: 16,
    dot: 'w-2.5 h-2.5',
  },
}

export function StatusBadge({
  status,
  label,
  showIcon = true,
  size = 'md',
  pulse = false,
  className,
}: StatusBadgeProps) {
  const config = statusConfig[status]
  const sizeStyles = sizeConfig[size]
  const Icon = config.icon

  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-full font-medium',
        config.bgColor,
        config.textColor,
        sizeStyles.padding,
        sizeStyles.text,
        className
      )}
    >
      {showIcon && (
        <span className="relative">
          <Icon size={sizeStyles.icon} />
          {pulse && (
            <span
              className={cn(
                'absolute inset-0 rounded-full animate-ping opacity-75',
                config.dotColor
              )}
            />
          )}
        </span>
      )}
      {label && <span>{label}</span>}
    </span>
  )
}

export default StatusBadge
