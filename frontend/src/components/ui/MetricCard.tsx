import React from 'react';
import { StatusBadge, type BadgeTone } from './StatusBadge';

interface MetricCardProps {
  label: string;
  value: string;
  unit?: string;
  delta?: string;
  deltaTone?: BadgeTone;
  subtitle?: string;
  icon?: React.ReactNode;
}

export const MetricCard: React.FC<MetricCardProps> = ({
  label,
  value,
  unit,
  delta,
  deltaTone = 'nominal',
  subtitle,
  icon,
}) => {
  return (
    <div className="rounded-xl border border-aero-border bg-aero-surface p-5 shadow-card transition-colors duration-150 hover:border-aero-sage">
      <div className="flex items-start justify-between gap-3">
        <span className="text-xs font-medium uppercase tracking-wider text-aero-muted">
          {label}
        </span>
        {icon && (
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-aero-soft text-aero-primary">
            {icon}
          </span>
        )}
      </div>

      <div className="mt-3 flex items-baseline gap-2">
        <span className="font-mono text-2xl font-semibold tracking-tight text-aero-text tabular-nums">
          {value}
        </span>
        {unit && (
          <span className="font-mono text-xs font-medium text-aero-muted">{unit}</span>
        )}
      </div>

      {(delta || subtitle) && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          {delta && <StatusBadge label={delta} tone={deltaTone} />}
          {subtitle && <span className="text-xs text-aero-muted">{subtitle}</span>}
        </div>
      )}
    </div>
  );
};
