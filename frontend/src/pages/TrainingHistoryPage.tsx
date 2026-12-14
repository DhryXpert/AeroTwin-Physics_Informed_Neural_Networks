import React, { useState } from 'react';
import { PageContainer } from '../components/layout/PageContainer';
import { ChartCard } from '../components/ui/ChartCard';
import { DataTable, type DataTableColumn } from '../components/ui/DataTable';
import { StatusBadge, statusToTone } from '../components/ui/StatusBadge';
import { useAeroTwinStore } from '../store/useAeroTwinStore';
import type { SimulationRecord, TrainingRun } from '../types/aerotwin';
import { formatScientific, formatTemp } from '../utils/units';

export const TrainingHistoryPage: React.FC = () => {
  const { simulations, trainingRuns, searchQuery, temperatureUnit, settings } =
    useAeroTwinStore();
  const [tab, setTab] = useState<'training' | 'simulations'>('training');

  const q = searchQuery.toLowerCase();
  const filteredRuns = trainingRuns.filter(
    (r) =>
      r.modelName.toLowerCase().includes(q) ||
      r.simulationName.toLowerCase().includes(q) ||
      r.modelVersion.toLowerCase().includes(q),
  );
  const filteredSims = simulations.filter(
    (s) =>
      s.name.toLowerCase().includes(q) ||
      s.scenarioType.toLowerCase().includes(q),
  );

  const runColumns: DataTableColumn<TrainingRun>[] = [
    {
      key: 'model',
      header: 'Model & Version',
      render: (r) => (
        <div>
          <div className="font-medium text-aero-text">{r.modelName}</div>
          <div className="font-mono text-[11px] text-aero-muted">{r.modelVersion}</div>
        </div>
      ),
    },
    {
      key: 'sim',
      header: 'Simulation',
      render: (r) => <span className="text-xs text-aero-text">{r.simulationName}</span>,
    },
    {
      key: 'status',
      header: 'Status',
      render: (r) => <StatusBadge label={r.status} tone={statusToTone(r.status)} dot />,
    },
    {
      key: 'epochs',
      header: 'Epochs',
      align: 'right',
      render: (r) => (
        <span className="font-mono text-xs tabular-nums">
          {r.currentEpoch.toLocaleString()} / {r.maxEpochs.toLocaleString()}
        </span>
      ),
    },
    {
      key: 'loss',
      header: 'Total Loss',
      align: 'right',
      render: (r) => (
        <span className="font-mono text-xs tabular-nums">{formatScientific(r.totalLoss)}</span>
      ),
    },
    {
      key: 'k',
      header: 'Inferred k̂',
      align: 'right',
      render: (r) => (
        <span className="font-mono text-xs tabular-nums">
          {r.estimatedK !== null ? `${r.estimatedK.toFixed(2)} W/m·K` : '—'}
        </span>
      ),
    },
  ];

  const simColumns: DataTableColumn<SimulationRecord>[] = [
    {
      key: 'name',
      header: 'Simulation Name',
      render: (s) => (
        <div>
          <div className="font-medium text-aero-text">{s.name}</div>
          <div className="text-[11px] text-aero-muted">{s.createdAt}</div>
        </div>
      ),
    },
    {
      key: 'scenario',
      header: 'Scenario',
      render: (s) => <StatusBadge label={s.scenarioType.replace('_', ' ')} tone="neutral" />,
    },
    {
      key: 'status',
      header: 'Status',
      render: (s) => <StatusBadge label={s.status} tone={statusToTone(s.status)} dot />,
    },
    {
      key: 'tmax',
      header: 'Peak Temp',
      align: 'right',
      render: (s) => (
        <span className="font-mono text-xs tabular-nums">
          {formatTemp(s.tMaxK, temperatureUnit)}
        </span>
      ),
    },
    {
      key: 'dur',
      header: 'Duration',
      align: 'right',
      render: (s) => <span className="font-mono text-xs tabular-nums">{s.durationSec}s</span>,
    },
  ];

  return (
    <PageContainer
      title="Training & Simulation History"
      subtitle="Auditable registry of PINN training runs, model versions, and thermal simulation records."
      demoNotice="Demo History: Records shown reflect local frontend state and sample runs."
    >
      <ChartCard
        title={tab === 'training' ? 'PINN Training Records' : 'Simulation Records'}
        subtitle="Use the header search bar to filter by model, version, or simulation name"
        badge="DEMO"
        action={
          <div className="flex rounded-lg border border-aero-border bg-aero-bg p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setTab('training')}
              className={`rounded-md px-3 py-1 font-medium transition-colors ${
                tab === 'training'
                  ? 'bg-aero-surface text-aero-forest shadow-card'
                  : 'text-aero-muted hover:text-aero-text'
              }`}
            >
              Training Runs ({filteredRuns.length})
            </button>
            <button
              type="button"
              onClick={() => setTab('simulations')}
              className={`rounded-md px-3 py-1 font-medium transition-colors ${
                tab === 'simulations'
                  ? 'bg-aero-surface text-aero-forest shadow-card'
                  : 'text-aero-muted hover:text-aero-text'
              }`}
            >
              Simulations ({filteredSims.length})
            </button>
          </div>
        }
      >
        {tab === 'training' ? (
          <DataTable
            columns={runColumns}
            data={filteredRuns}
            rowKey={(r) => r.id}
            compact={settings.compactTables}
          />
        ) : (
          <DataTable
            columns={simColumns}
            data={filteredSims}
            rowKey={(s) => s.id}
            compact={settings.compactTables}
          />
        )}
      </ChartCard>
    </PageContainer>
  );
};
