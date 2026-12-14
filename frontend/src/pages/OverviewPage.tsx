import React from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowUpRight,
  Cpu,
  Flame,
  Gauge,
  Layers,
} from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { PageContainer } from '../components/layout/PageContainer';
import { TrainingProgress } from '../components/pinn/TrainingProgress';
import { TemperatureLegend } from '../components/twin/TemperatureLegend';
import { TurbineViewer } from '../components/twin/TurbineViewer';
import { ChartCard } from '../components/ui/ChartCard';
import { DataTable, type DataTableColumn } from '../components/ui/DataTable';
import { MetricCard } from '../components/ui/MetricCard';
import { StatusBadge, statusToTone } from '../components/ui/StatusBadge';
import {
  DEMO_BENCHMARKS,
  DEMO_SENSORS,
  DEMO_TEMP_DISTRIBUTION,
} from '../services/demoData';
import { useAeroTwinStore } from '../store/useAeroTwinStore';
import type { SimulationRecord } from '../types/aerotwin';
import { convertTemp, formatScientific, formatTemp } from '../utils/units';

export const OverviewPage: React.FC = () => {
  const {
    simulations,
    trainingRuns,
    activeProjectId,
    searchQuery,
    temperatureUnit,
  } = useAeroTwinStore();

  const projectSims = simulations.filter(
    (s) =>
      s.projectId === activeProjectId &&
      s.name.toLowerCase().includes(searchQuery.toLowerCase()),
  );
  const projectRuns = trainingRuns.filter((r) => r.projectId === activeProjectId);
  const activeRun = projectRuns.find((r) => r.status === 'running') ?? projectRuns[0];

  const completedWithErr = projectSims.filter((s) => s.relativeL2Error !== null);
  const avgErrorPct =
    completedWithErr.length > 0
      ? (completedWithErr.reduce((acc, s) => acc + (s.relativeL2Error ?? 0), 0) /
          completedWithErr.length) *
        100
      : 0;

  const latestResidual =
    projectSims.find((s) => s.pdeResidual !== null)?.pdeResidual ?? 0.000038;

  const chartData = DEMO_TEMP_DISTRIBUTION.map((pt) => ({
    ...pt,
    leadingEdge: Number(convertTemp(pt.leadingEdgeK, temperatureUnit).toFixed(1)),
    midChord: Number(convertTemp(pt.midChordK, temperatureUnit).toFixed(1)),
    coolingChannel: Number(convertTemp(pt.coolingChannelK, temperatureUnit).toFixed(1)),
  }));

  const simColumns: DataTableColumn<SimulationRecord>[] = [
    {
      key: 'name',
      header: 'Simulation',
      render: (row) => (
        <div>
          <div className="font-medium text-aero-text">{row.name}</div>
          <div className="text-[11px] text-aero-muted">{row.createdAt}</div>
        </div>
      ),
    },
    {
      key: 'status',
      header: 'Status',
      render: (row) => <StatusBadge label={row.status} tone={statusToTone(row.status)} dot />,
    },
    {
      key: 'tMax',
      header: 'Peak Temp',
      align: 'right',
      render: (row) => (
        <span className="font-mono text-xs tabular-nums">
          {formatTemp(row.tMaxK, temperatureUnit)}
        </span>
      ),
    },
    {
      key: 'err',
      header: 'Rel. L₂',
      align: 'right',
      render: (row) => (
        <span className="font-mono text-xs tabular-nums">
          {row.relativeL2Error !== null ? `${(row.relativeL2Error * 100).toFixed(2)}%` : '—'}
        </span>
      ),
    },
  ];

  return (
    <PageContainer
      title="Engineering Intelligence, Powered by Physics."
      subtitle="Monitor simulations, explore thermal behavior and manage physics-informed machine learning models."
      demoNotice="Frontend Demo Mode: KPIs, 3D thermal fields, and sensor summaries below use illustrative sample/synthetic data and do not represent live hardware or backend PINN inference."
      actions={
        <Link
          to="/simulations"
          className="inline-flex items-center gap-1.5 rounded-lg bg-aero-primary px-3.5 py-2 text-xs font-medium text-aero-surface hover:bg-aero-forest"
        >
          New Simulation
          <ArrowUpRight className="h-3.5 w-3.5" />
        </Link>
      }
    >
      {/* KPI Grid */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="Total Simulations"
          value={String(projectSims.length)}
          unit="runs"
          delta="Demo workspace"
          deltaTone="demo"
          subtitle="2D heat conduction"
          icon={<Layers className="h-4 w-4" />}
        />
        <MetricCard
          label="Active PINN Models"
          value={String(projectRuns.length)}
          unit="models"
          delta={`${projectRuns.filter((r) => r.status === 'running').length} training`}
          deltaTone="running"
          subtitle="PyTorch + DeepXDE"
          icon={<Cpu className="h-4 w-4" />}
        />
        <MetricCard
          label="Avg Prediction Error"
          value={avgErrorPct.toFixed(2)}
          unit="% L₂"
          delta="Target < 2.0%"
          deltaTone="nominal"
          subtitle="vs. FDM baseline (Demo)"
          icon={<Gauge className="h-4 w-4" />}
        />
        <MetricCard
          label="Physics Residual"
          value={formatScientific(latestResidual)}
          unit="MSE"
          delta="PDE + BC"
          deltaTone="nominal"
          subtitle="Sampled collocation"
          icon={<Flame className="h-4 w-4" />}
        />
      </div>

      {/* Interactive Turbine Preview + Temperature Distribution Chart */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <ChartCard
          title="Interactive Turbine Preview"
          subtitle="Procedural 3D blade thermal map (t = 18.0s snapshot)"
          badge="DEMO"
          className="lg:col-span-7"
          action={
            <Link
              to="/studio"
              className="inline-flex items-center gap-1 rounded-lg border border-aero-border bg-aero-bg px-2.5 py-1.5 text-xs font-medium text-aero-forest hover:bg-aero-soft"
            >
              Open Studio
              <ArrowUpRight className="h-3.5 w-3.5" />
            </Link>
          }
        >
          <div className="space-y-3">
            <TurbineViewer
              timeSec={18}
              maxTimeSec={30}
              tMinK={600}
              tMaxK={1214}
              heightClass="h-[310px]"
            />
            <TemperatureLegend tMinK={600} tMaxK={1214} />
          </div>
        </ChartCard>

        <ChartCard
          title="Temperature Distribution Over Time"
          subtitle={`Transient thermal evolution across blade zones (°${temperatureUnit})`}
          badge="DEMO"
          className="lg:col-span-5"
        >
          <div className="h-[365px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 10, right: 12, left: 0, bottom: 5 }}>
                <CartesianGrid stroke="#DEE4D9" strokeDasharray="4 4" vertical={false} />
                <XAxis
                  dataKey="timeSec"
                  tick={{ fill: '#788379', fontSize: 11 }}
                  tickFormatter={(v) => `${v}s`}
                  axisLine={{ stroke: '#DEE4D9' }}
                />
                <YAxis
                  tick={{ fill: '#788379', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#FFFFFF',
                    borderColor: '#DEE4D9',
                    borderRadius: '10px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Line
                  type="monotone"
                  dataKey="leadingEdge"
                  name="Leading Edge"
                  stroke="#173D2D"
                  strokeWidth={2.2}
                  dot={{ r: 3 }}
                />
                <Line
                  type="monotone"
                  dataKey="midChord"
                  name="Mid-Chord"
                  stroke="#245C43"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="coolingChannel"
                  name="Cooling Channel"
                  stroke="#A8BCA5"
                  strokeWidth={2}
                  strokeDasharray="4 4"
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>

      {/* Training Progress, Sensor Summary & Simulation Status */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-aero-text">Model Training Progress</h2>
            <Link to="/pinn-lab" className="text-xs font-medium text-aero-primary hover:underline">
              PINN Lab
            </Link>
          </div>
          {activeRun && <TrainingProgress run={activeRun} />}
        </div>

        <div className="rounded-xl border border-aero-border bg-aero-surface p-5 shadow-card">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <h2 className="text-sm font-semibold text-aero-text">Sensor Monitoring Summary</h2>
              <StatusBadge label="SYNTHETIC" tone="demo" />
            </div>
            <Link to="/sensors" className="text-xs font-medium text-aero-primary hover:underline">
              Inspect
            </Link>
          </div>
          <ul className="mt-3 space-y-2.5">
            {DEMO_SENSORS.map((sensor) => (
              <li
                key={sensor.id}
                className="flex items-center justify-between rounded-lg border border-aero-border bg-aero-bg px-3 py-2 text-xs"
              >
                <div className="flex items-center gap-2">
                  <Activity className="h-3.5 w-3.5 text-aero-primary" />
                  <div>
                    <div className="font-mono font-medium text-aero-text">{sensor.code}</div>
                    <div className="text-[11px] text-aero-muted">{sensor.zone}</div>
                  </div>
                </div>
                <div className="text-right">
                  <div className="font-mono font-semibold text-aero-text tabular-nums">
                    {formatTemp(sensor.currentTempK, temperatureUnit)}
                  </div>
                  <StatusBadge label={sensor.status} tone={statusToTone(sensor.status)} />
                </div>
              </li>
            ))}
          </ul>
        </div>

        <div className="rounded-xl border border-aero-border bg-aero-surface p-5 shadow-card">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-aero-text">Model Performance Metrics</h2>
            <Link to="/analytics" className="text-xs font-medium text-aero-primary hover:underline">
              Benchmark
            </Link>
          </div>
          <div className="mt-3 space-y-2.5">
            {DEMO_BENCHMARKS.slice(0, 3).map((bm) => (
              <div
                key={bm.id}
                className="rounded-lg border border-aero-border bg-aero-bg px-3 py-2.5 text-xs"
              >
                <div className="flex items-center justify-between">
                  <span className="font-medium text-aero-text">{bm.modelName}</span>
                  <span className="font-mono text-aero-forest">{bm.speedupFactor}x speedup</span>
                </div>
                <div className="mt-1 flex items-center justify-between font-mono text-[11px] text-aero-muted tabular-nums">
                  <span>Rel. L₂: {bm.relativeL2Pct.toFixed(2)}%</span>
                  <span>RMSE: {bm.rmseK.toFixed(2)} K</span>
                  <span>{bm.inferenceMs} ms</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Recent Simulation Activity */}
      <ChartCard
        title="Recent Simulation Activity"
        subtitle="Filtered by active project and global search query"
        badge="DEMO"
        action={
          <Link to="/history" className="text-xs font-medium text-aero-primary hover:underline">
            View Full History
          </Link>
        }
      >
        <DataTable
          columns={simColumns}
          data={projectSims}
          rowKey={(r) => r.id}
          compact
        />
      </ChartCard>
    </PageContainer>
  );
};
