import React from 'react';

export type BadgeTone =
  | 'nominal'
  | 'running'
  | 'warning'
  | 'critical'
  | 'neutral'
  | 'demo';

const TONE_CLASSES: Record<BadgeTone, string> = {
  nominal: 'bg-aero-soft text-aero-forest border-aero-sage',
  running: 'bg-aero-soft text-aero-primary border-aero-accent',
  warning: 'bg-[#FDF3E3] text-[#7A4B12] border-[#E7C896]',
  critical: 'bg-[#FBEAEA] text-[#8B2626] border-[#E2B3B3]',
  neutral: 'bg-aero-sidebar text-aero-text border-aero-border',
  demo: 'bg-aero-sidebar text-aero-muted border-aero-border',
};

interface StatusBadgeProps {
  label: string;
  tone?: BadgeTone;
  dot?: boolean;
  className?: string;
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({
  label,
  tone = 'neutral',
  dot = false,
  className = '',
}) => {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium tracking-wide ${TONE_CLASSES[tone]} ${className}`}
    >
      {dot && (
        <span
          className={`h-1.5 w-1.5 rounded-full ${
            tone === 'running'
              ? 'bg-aero-primary'
              : tone === 'warning'
                ? 'bg-[#B7791F]'
                : tone === 'critical'
                  ? 'bg-[#C53030]'
                  : 'bg-aero-forest'
          }`}
        />
      )}
      {label}
    </span>
  );
};

export function statusToTone(status: string): BadgeTone {
  switch (status) {
    case 'completed':
    case 'nominal':
    case 'active':
      return 'nominal';
    case 'running':
    case 'queued':
      return 'running';
    case 'elevated':
    case 'warning':
    case 'draft':
      return 'warning';
    case 'failed':
    case 'cancelled':
    case 'critical':
      return 'critical';
    default:
      return 'neutral';
  }
}
