import React from 'react'
import { cn } from '../../utils/cn'

export interface LoadingSpinnerProps {
  /** Size of the spinner */
  size?: 'sm' | 'md' | 'lg' | 'xl'
  /** Color variant */
  color?: 'primary' | 'white' | 'gray'
  /** Loading text */
  label?: string
  /** Center in container */
  centered?: boolean
  /** Additional class names */
  className?: string
}

const sizeConfig = {
  sm: 'w-4 h-4 border-2',
  md: 'w-6 h-6 border-2',
  lg: 'w-8 h-8 border-3',
  xl: 'w-12 h-12 border-4',
}

const colorConfig = {
  primary: 'border-primary-500 border-t-transparent',
  white: 'border-white border-t-transparent',
  gray: 'border-gray-400 border-t-transparent',
}

export function LoadingSpinner({
  size = 'md',
  color = 'primary',
  label,
  centered = false,
  className,
}: LoadingSpinnerProps) {
  const spinner = (
    <div className={cn('flex items-center gap-3', className)}>
      <div
        className={cn(
          'rounded-full animate-spin',
          sizeConfig[size],
          colorConfig[color]
        )}
      />
      {label && (
        <span className={cn(
          'text-sm',
          color === 'white' ? 'text-white' : 'text-gray-600'
        )}>
          {label}
        </span>
      )}
    </div>
  )

  if (centered) {
    return (
      <div className="flex items-center justify-center w-full h-full min-h-[100px]">
        {spinner}
      </div>
    )
  }

  return spinner
}

export default LoadingSpinner
