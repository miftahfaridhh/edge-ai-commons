import React, { useState, useMemo } from 'react'
import { ChevronUp, ChevronDown, ChevronsUpDown } from 'lucide-react'
import { cn } from '../../utils/cn'
import type { TableColumn, TableRow } from '../../types'

export interface DataTableProps<T extends TableRow> {
  /** Table columns configuration */
  columns: TableColumn<T>[]
  /** Table data rows */
  data: T[]
  /** Enable sorting */
  sortable?: boolean
  /** Enable pagination */
  paginated?: boolean
  /** Rows per page */
  pageSize?: number
  /** Loading state */
  loading?: boolean
  /** Empty state message */
  emptyMessage?: string
  /** Row click handler */
  onRowClick?: (row: T) => void
  /** Selected row ID */
  selectedRowId?: string | number
  /** Striped rows */
  striped?: boolean
  /** Compact mode */
  compact?: boolean
  /** Dark mode */
  dark?: boolean
  /** Additional class names */
  className?: string
}

type SortDirection = 'asc' | 'desc' | null

export function DataTable<T extends TableRow>({
  columns,
  data,
  sortable = true,
  paginated = false,
  pageSize = 10,
  loading = false,
  emptyMessage = 'No data available',
  onRowClick,
  selectedRowId,
  striped = true,
  compact = false,
  dark = false,
  className,
}: DataTableProps<T>) {
  const [sortKey, setSortKey] = useState<string | null>(null)
  const [sortDirection, setSortDirection] = useState<SortDirection>(null)
  const [currentPage, setCurrentPage] = useState(1)

  // Handle sort
  const handleSort = (key: string) => {
    if (!sortable) return

    if (sortKey === key) {
      // Cycle through: asc -> desc -> null
      if (sortDirection === 'asc') {
        setSortDirection('desc')
      } else if (sortDirection === 'desc') {
        setSortDirection(null)
        setSortKey(null)
      }
    } else {
      setSortKey(key)
      setSortDirection('asc')
    }
  }

  // Sort data
  const sortedData = useMemo(() => {
    if (!sortKey || !sortDirection) return data

    return [...data].sort((a, b) => {
      const aVal = a[sortKey]
      const bVal = b[sortKey]

      if (aVal === bVal) return 0
      if (aVal === null || aVal === undefined) return 1
      if (bVal === null || bVal === undefined) return -1

      const comparison = aVal < bVal ? -1 : 1
      return sortDirection === 'asc' ? comparison : -comparison
    })
  }, [data, sortKey, sortDirection])

  // Paginate data
  const paginatedData = useMemo(() => {
    if (!paginated) return sortedData

    const start = (currentPage - 1) * pageSize
    return sortedData.slice(start, start + pageSize)
  }, [sortedData, paginated, currentPage, pageSize])

  const totalPages = Math.ceil(data.length / pageSize)

  // Render sort icon
  const renderSortIcon = (key: string, isSortable: boolean) => {
    if (!sortable || !isSortable) return null

    if (sortKey !== key) {
      return <ChevronsUpDown size={14} className="opacity-50" />
    }

    return sortDirection === 'asc' ? (
      <ChevronUp size={14} />
    ) : (
      <ChevronDown size={14} />
    )
  }

  return (
    <div className={cn('overflow-hidden rounded-lg', dark ? 'bg-gray-800' : 'bg-white shadow', className)}>
      <div className="overflow-x-auto">
        <table className="w-full">
          <thead className={cn(dark ? 'bg-gray-700' : 'bg-gray-50')}>
            <tr>
              {columns.map((column) => (
                <th
                  key={column.key}
                  className={cn(
                    'text-left font-medium',
                    dark ? 'text-gray-300' : 'text-gray-600',
                    compact ? 'px-3 py-2 text-xs' : 'px-4 py-3 text-sm',
                    sortable && column.sortable !== false && 'cursor-pointer select-none hover:bg-gray-100/50'
                  )}
                  style={{ width: column.width }}
                  onClick={() => column.sortable !== false && handleSort(column.key)}
                >
                  <div className="flex items-center gap-1">
                    {column.header}
                    {renderSortIcon(column.key, column.sortable !== false)}
                  </div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody className={cn('divide-y', dark ? 'divide-gray-700' : 'divide-gray-200')}>
            {loading ? (
              <tr>
                <td
                  colSpan={columns.length}
                  className={cn('text-center', compact ? 'py-8' : 'py-12')}
                >
                  <div className="flex items-center justify-center gap-2">
                    <div className="w-4 h-4 border-2 border-primary-500 border-t-transparent rounded-full animate-spin" />
                    <span className={dark ? 'text-gray-400' : 'text-gray-500'}>Loading...</span>
                  </div>
                </td>
              </tr>
            ) : paginatedData.length === 0 ? (
              <tr>
                <td
                  colSpan={columns.length}
                  className={cn(
                    'text-center',
                    dark ? 'text-gray-400' : 'text-gray-500',
                    compact ? 'py-8' : 'py-12'
                  )}
                >
                  {emptyMessage}
                </td>
              </tr>
            ) : (
              paginatedData.map((row, index) => (
                <tr
                  key={row.id}
                  className={cn(
                    'transition-colors',
                    onRowClick && 'cursor-pointer',
                    selectedRowId === row.id
                      ? dark ? 'bg-primary-900/30' : 'bg-primary-50'
                      : '',
                    striped && index % 2 === 1 && (dark ? 'bg-gray-750' : 'bg-gray-50/50'),
                    onRowClick && (dark ? 'hover:bg-gray-700' : 'hover:bg-gray-100')
                  )}
                  onClick={() => onRowClick?.(row)}
                >
                  {columns.map((column) => (
                    <td
                      key={column.key}
                      className={cn(
                        dark ? 'text-gray-200' : 'text-gray-900',
                        compact ? 'px-3 py-2 text-xs' : 'px-4 py-3 text-sm'
                      )}
                    >
                      {column.render
                        ? column.render(row[column.key], row)
                        : String(row[column.key] ?? '-')}
                    </td>
                  ))}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {/* Pagination */}
      {paginated && totalPages > 1 && (
        <div className={cn(
          'flex items-center justify-between px-4 py-3 border-t',
          dark ? 'border-gray-700' : 'border-gray-200'
        )}>
          <div className={cn('text-sm', dark ? 'text-gray-400' : 'text-gray-500')}>
            Showing {((currentPage - 1) * pageSize) + 1} to{' '}
            {Math.min(currentPage * pageSize, data.length)} of {data.length}
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => setCurrentPage(p => Math.max(1, p - 1))}
              disabled={currentPage === 1}
              className={cn(
                'px-3 py-1 rounded text-sm',
                currentPage === 1
                  ? 'opacity-50 cursor-not-allowed'
                  : dark ? 'hover:bg-gray-700' : 'hover:bg-gray-100'
              )}
            >
              Previous
            </button>
            <span className={cn('text-sm', dark ? 'text-gray-300' : 'text-gray-700')}>
              {currentPage} / {totalPages}
            </span>
            <button
              onClick={() => setCurrentPage(p => Math.min(totalPages, p + 1))}
              disabled={currentPage === totalPages}
              className={cn(
                'px-3 py-1 rounded text-sm',
                currentPage === totalPages
                  ? 'opacity-50 cursor-not-allowed'
                  : dark ? 'hover:bg-gray-700' : 'hover:bg-gray-100'
              )}
            >
              Next
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

export default DataTable
