import React from 'react';

interface LoadingStateProps {
  label?: string;
  rows?: number;
}

export const LoadingState: React.FC<LoadingStateProps> = ({
  label = 'Loading simulation workspace...',
  rows = 3,
}) => {
  return (
    <div className="rounded-xl border border-aero-border bg-aero-surface p-6 shadow-card">
      <div className="flex items-center gap-3">
        <div className="h-4 w-4 animate-spin rounded-full border-2 border-aero-soft border-t-aero-primary" />
        <span className="text-sm font-medium text-aero-text">{label}</span>
      </div>
      <div className="mt-4 space-y-2.5">
        {Array.from({ length: rows }).map((_, i) => (
          <div key={i} className="h-4 w-full rounded bg-aero-sidebar" />
        ))}
      </div>
    </div>
  );
};
