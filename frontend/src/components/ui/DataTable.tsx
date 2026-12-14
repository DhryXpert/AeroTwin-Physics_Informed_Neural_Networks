import React from 'react';
import { EmptyState } from './EmptyState';

export interface DataTableColumn<T> {
  key: string;
  header: string;
  align?: 'left' | 'right';
  render: (row: T) => React.ReactNode;
}

interface DataTableProps<T> {
  columns: DataTableColumn<T>[];
  data: T[];
  rowKey: (row: T) => string;
  onRowClick?: (row: T) => void;
  compact?: boolean;
  emptyTitle?: string;
  emptyDescription?: string;
}

export function DataTable<T>({
  columns,
  data,
  rowKey,
  onRowClick,
  compact = false,
  emptyTitle = 'No matching records',
  emptyDescription = 'Adjust your search query or create a new record to populate this table.',
}: DataTableProps<T>) {
  if (data.length === 0) {
    return <EmptyState title={emptyTitle} description={emptyDescription} />;
  }

  return (
    <div className="overflow-x-auto rounded-xl border border-aero-border bg-aero-surface">
      <table className="w-full border-collapse text-left text-sm">
        <thead>
          <tr className="border-b border-aero-border bg-aero-sidebar text-xs font-semibold uppercase tracking-wider text-aero-muted">
            {columns.map((col) => (
              <th
                key={col.key}
                className={`px-4 ${compact ? 'py-2.5' : 'py-3'} ${
                  col.align === 'right' ? 'text-right' : 'text-left'
                }`}
              >
                {col.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-aero-border">
          {data.map((row) => (
            <tr
              key={rowKey(row)}
              onClick={onRowClick ? () => onRowClick(row) : undefined}
              className={`transition-colors duration-100 hover:bg-aero-bg ${
                onRowClick ? 'cursor-pointer' : ''
              }`}
            >
              {columns.map((col) => (
                <td
                  key={col.key}
                  className={`px-4 ${compact ? 'py-2.5' : 'py-3.5'} text-aero-text ${
                    col.align === 'right' ? 'text-right' : 'text-left'
                  }`}
                >
                  {col.render(row)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
