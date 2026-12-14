import React from 'react';
import {
  Bar,
  BarChart,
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
import { ChartCard } from '../components/ui/ChartCard';
import { DataTable, type DataTableColumn } from '../components/ui/DataTable';
import { StatusBadge } from '../components/ui/StatusBadge';
import { DEMO_BENCHMARKS, DEMO_LOSS_CURVE } from '../services/demoData';
import type { BenchmarkComparison } from '../types/aerotwin';
import { formatScientific } from '../utils/units';

export const AnalyticsPage: React.FC = () => {
  const columns: DataTableColumn<BenchmarkComparison>[] = [
    {
      key: 'model',
      header: 'Model / Solver',
      render: (r) => <span className="font-medium text-aero-text">{r.modelName}</span>,
    },
    {
      key: 'type',
      header: 'Type',
      render: (r) => <StatusBadge label={r.solverType} tone="demo" />,
    },
    {
      key: 'l2',
      header: 'Rel. L₂ (%)',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{r.relativeL2Pct.toFixed(2)}%</span>,
    },
    {
      key: 'rmse',
      header: 'RMSE (K)',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{r.rmseK.toFixed(2)}</span>,
    },
    {
      key: 'res',
      header: 'PDE Residual',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">{formatScientific(r.meanPdeResidual)}</span>
      ),
    },
    {
      key: 'latency',
      header: 'Inference (ms)',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{r.inferenceMs.toFixed(1)}</span>,
    },
    {
      key: 'speedup',
      header: 'Speedup',
      align: 'right',
      render: (r) => (
        <span className="font-mono font-semibold text-aero-forest tabular-nums">
          {r.speedupFactor.toFixed(1)}x
        </span>
      ),
    },
  ];

  return (
    <PageContainer
      title="Analytics & Benchmarking"
      subtitle="Compare PINN accuracy, physics residual trends, and inference latency against numerical baselines."
      demoNotice="Placeholder Benchmark Metrics: Figures below are illustrative demo comparisons (not measured experimental or executed solver results)."
    >
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <ChartCard
          title="Prediction Error & Inference Latency (PINN vs. FDM)"
          subtitle="Lower RMSE and lower latency indicate superior surrogate efficiency"
          badge="DEMO"
        >
          <div className="h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={DEMO_BENCHMARKS} margin={{ top: 10, right: 16, left: 0, bottom: 5 }}>
                <CartesianGrid stroke="#DEE4D9" strokeDasharray="4 4" vertical={false} />
                <XAxis
                  dataKey="modelName"
                  tick={{ fill: '#788379', fontSize: 10 }}
                  axisLine={{ stroke: '#DEE4D9' }}
                />
                <YAxis tick={{ fill: '#788379', fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#FFFFFF',
                    borderColor: '#DEE4D9',
                    borderRadius: '10px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="rmseK" name="RMSE (K)" fill="#245C43" radius={[6, 6, 0, 0]} />
                <Bar
                  dataKey="inferenceMs"
                  name="Inference (ms)"
                  fill="#B7CF83"
                  radius={[6, 6, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <ChartCard
          title="Physics Residual Trend"
          subtitle="PDE residual decay across training epochs (log scale)"
          badge="DEMO"
        >
          <div className="h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={DEMO_LOSS_CURVE} margin={{ top: 10, right: 16, left: 4, bottom: 5 }}>
                <CartesianGrid stroke="#DEE4D9" strokeDasharray="4 4" vertical={false} />
                <XAxis
                  dataKey="epoch"
                  tick={{ fill: '#788379', fontSize: 11 }}
                  axisLine={{ stroke: '#DEE4D9' }}
                />
                <YAxis
                  scale="log"
                  domain={['auto', 'auto']}
                  tick={{ fill: '#788379', fontSize: 11 }}
                  tickFormatter={(v: number) => v.toExponential(0)}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(v: number) => v.toExponential(2)}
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
                  dataKey="physicsLoss"
                  name="PDE Residual"
                  stroke="#173D2D"
                  strokeWidth={2.2}
                />
                <Line
                  type="monotone"
                  dataKey="bcLoss"
                  name="BC Residual"
                  stroke="#A8BCA5"
                  strokeWidth={2}
                  strokeDasharray="4 4"
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>

      <ChartCard
        title="PINN vs. Numerical Baseline Summary"
        subtitle="Demonstrating target speedup and error criteria from docs/PRD.md"
        badge="PLACEHOLDER"
      >
        <DataTable columns={columns} data={DEMO_BENCHMARKS} rowKey={(r) => r.id} />
      </ChartCard>
    </PageContainer>
  );
};
