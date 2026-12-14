import React from 'react';
import { StatusBadge, statusToTone } from '../ui/StatusBadge';
import type { TrainingRun } from '../../types/aerotwin';
import { formatScientific } from '../../utils/units';

interface TrainingProgressProps {
  run: TrainingRun;
}

export const TrainingProgress: React.FC<TrainingProgressProps> = ({ run }) => {
  const pct =
    run.maxEpochs > 0
      ? Math.min(100, Math.round((run.currentEpoch / run.maxEpochs) * 100))
      : 0;

  return (
    <div className="rounded-xl border border-aero-border bg-aero-surface p-4 shadow-card">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <span className="text-sm font-semibold text-aero-text">{run.modelName}</span>
            <StatusBadge label="DEMO" tone="demo" />
          </div>
          <p className="text-xs text-aero-muted">{run.simulationName}</p>
        </div>
        <StatusBadge label={run.status} tone={statusToTone(run.status)} dot />
      </div>

      <div className="mt-3">
        <div className="mb-1 flex items-center justify-between font-mono text-xs text-aero-muted tabular-nums">
          <span>
            Epoch {run.currentEpoch.toLocaleString()} / {run.maxEpochs.toLocaleString()}
          </span>
          <span className="font-semibold text-aero-text">{pct}%</span>
        </div>
        <div className="h-2 w-full overflow-hidden rounded-full bg-aero-sidebar">
          <div
            className="h-full rounded-full bg-aero-primary transition-all duration-300"
            style={{ width: `${pct}%` }}
          />
        </div>
      </div>

      <div className="mt-3 grid grid-cols-3 gap-2 border-t border-aero-border pt-3 text-xs">
        <div>
          <span className="block text-[11px] text-aero-muted">Total Loss</span>
          <span className="font-mono font-medium text-aero-text tabular-nums">
            {formatScientific(run.totalLoss)}
          </span>
        </div>
        <div>
          <span className="block text-[11px] text-aero-muted">Physics Loss</span>
          <span className="font-mono font-medium text-aero-text tabular-nums">
            {formatScientific(run.physicsLoss)}
          </span>
        </div>
        <div>
          <span className="block text-[11px] text-aero-muted">
            {run.estimatedK !== null ? 'Inferred k̂' : 'Rel. L₂'}
          </span>
          <span className="font-mono font-medium text-aero-forest tabular-nums">
            {run.estimatedK !== null
              ? `${run.estimatedK.toFixed(2)} W/m·K`
              : run.relativeL2Error !== null
                ? `${(run.relativeL2Error * 100).toFixed(2)}%`
                : '—'}
          </span>
        </div>
      </div>
    </div>
  );
};
