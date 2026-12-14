import React from 'react';
import { Inbox } from 'lucide-react';

interface EmptyStateProps {
  title: string;
  description: string;
  action?: React.ReactNode;
}

export const EmptyState: React.FC<EmptyStateProps> = ({
  title,
  description,
  action,
}) => {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-aero-border bg-aero-bg/60 px-6 py-10 text-center">
      <div className="flex h-10 w-10 items-center justify-center rounded-full bg-aero-soft text-aero-primary">
        <Inbox className="h-5 w-5" />
      </div>
      <h3 className="mt-3 text-sm font-semibold text-aero-text">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-aero-muted">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
};
