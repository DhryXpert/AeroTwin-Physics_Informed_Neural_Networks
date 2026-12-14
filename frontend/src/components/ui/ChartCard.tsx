import React from 'react';
import { StatusBadge } from './StatusBadge';

interface ChartCardProps {
  title: string;
  subtitle?: string;
  badge?: string;
  action?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}

export const ChartCard: React.FC<ChartCardProps> = ({
  title,
  subtitle,
  badge,
  action,
  children,
  className = '',
}) => {
  return (
    <section
      className={`flex flex-col rounded-xl border border-aero-border bg-aero-surface p-5 shadow-card ${className}`}
    >
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-base font-semibold text-aero-text">{title}</h2>
            {badge && <StatusBadge label={badge} tone="demo" />}
          </div>
          {subtitle && <p className="mt-0.5 text-xs text-aero-muted">{subtitle}</p>}
        </div>
        {action && <div className="flex items-center gap-2">{action}</div>}
      </div>
      <div className="flex-1">{children}</div>
    </section>
  );
};
