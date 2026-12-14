import React, { useState } from 'react';
import { Cpu, Play } from 'lucide-react';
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
import { ChartCard } from '../components/ui/ChartCard';
import { MetricCard } from '../components/ui/MetricCard';
import { DEFAULT_PINN_CONFIG, DEMO_LOSS_CURVE } from '../services/demoData';
import { useAeroTwinStore } from '../store/useAeroTwinStore';
import type { PINNArchitectureConfig } from '../types/aerotwin';
import { formatScientific } from '../utils/units';

export const PinnLaboratoryPage: React.FC = () => {
  const { trainingRuns, activeProjectId, addTrainingRun } = useAeroTwinStore();
  const [config, setConfig] = useState<PINNArchitectureConfig>(DEFAULT_PINN_CONFIG);

  const latestRun = trainingRuns[0];

  const handleLaunchDemoRun = () => {
    addTrainingRun({
      id: `run-${106 + trainingRuns.length}`,
      projectId: activeProjectId,
      simulationName: 'Lab-Configured-2D-Heat',
      modelName: config.name || 'CustomPINN-Demo',
      modelVersion: `v0.5.${trainingRuns.length}-demo`,
      architecture: config,
      status: 'running',
      currentEpoch: 1500,
      maxEpochs: config.adamEpochs + config.lbfgsEpochs,
      totalLoss: 0.0124,
      dataLoss: 0.0038,
      physicsLoss: 0.0054,
      bcLoss: 0.0021,
      estimatedK: config.inverseEnabled ? 12.4 : null,
      relativeL2Error: null,
      inferenceMs: null,
      startedAt: new Date().toISOString().slice(0, 16).replace('T', ' '),
      isDemo: true,
    });
  };

  return (
    <PageContainer
      title="PINN Laboratory"
      subtitle="Configure neural architectures, physics loss weights, and monitor composite residual convergence."
      demoNotice="Backend Placeholder: Loss metrics and epoch progress below are illustrative demo traces. Actual PyTorch + DeepXDE automatic differentiation training will execute via POST /api/v1/training-runs."
    >
      {/* Loss KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="Total Loss"
          value={formatScientific(latestRun.totalLoss)}
          delta="Demo trace"
          deltaTone="demo"
          subtitle={`Epoch ${latestRun.currentEpoch.toLocaleString()}`}
        />
        <MetricCard
          label="Data Loss (Sensor)"
          value={formatScientific(latestRun.dataLoss)}
          delta={`λ = ${config.lambdaData}`}
          deltaTone="neutral"
          subtitle="MSE on observations"
        />
        <MetricCard
          label="Physics Loss (PDE)"
          value={formatScientific(latestRun.physicsLoss)}
          delta={`λ = ${config.lambdaPde}`}
          deltaTone="nominal"
          subtitle="Heat eq. residual"
        />
        <MetricCard
          label="Boundary Loss (BC)"
          value={formatScientific(latestRun.bcLoss)}
          delta={`λ = ${config.lambdaBc}`}
          deltaTone="nominal"
          subtitle="Robin / Dirichlet"
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Architecture & Training Config */}
        <div className="space-y-5 lg:col-span-5">
          <div className="rounded-xl border border-aero-border bg-aero-surface p-5 shadow-card space-y-4">
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-aero-primary" />
              <h2 className="text-base font-semibold text-aero-text">
                Model Architecture & Training Config
              </h2>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="sm:col-span-2">
                <label className="block text-xs font-medium text-aero-text" htmlFor="pinn-name">
                  Model Configuration Name
                </label>
                <input
                  id="pinn-name"
                  type="text"
                  value={config.name}
                  onChange={(e) => setConfig((c) => ({ ...c, name: e.target.value }))}
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-3 py-1.5 text-sm text-aero-text focus:border-aero-primary focus:outline-none"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-aero-text" htmlFor="pinn-arch">
                  Architecture
                </label>
                <select
                  id="pinn-arch"
                  value={config.architectureType}
                  onChange={(e) =>
                    setConfig((c) => ({
                      ...c,
                      architectureType: e.target.value as PINNArchitectureConfig['architectureType'],
                    }))
                  }
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-2.5 py-1.5 text-xs text-aero-text"
                >
                  <option value="mlp">Standard MLP</option>
                  <option value="fourier_mlp">Fourier-Feature MLP</option>
                  <option value="resnet_pinn">Residual PINN</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-aero-text" htmlFor="pinn-act">
                  Activation
                </label>
                <select
                  id="pinn-act"
                  value={config.activation}
                  onChange={(e) =>
                    setConfig((c) => ({
                      ...c,
                      activation: e.target.value as PINNArchitectureConfig['activation'],
                    }))
                  }
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-2.5 py-1.5 text-xs text-aero-text"
                >
                  <option value="tanh">tanh (C∞ smooth)</option>
                  <option value="sin">sin (SIREN)</option>
                  <option value="gelu">GELU</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-aero-text" htmlFor="pinn-layers">
                  Hidden Layers
                </label>
                <input
                  id="pinn-layers"
                  type="number"
                  min={2}
                  max={10}
                  value={config.hiddenLayers}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, hiddenLayers: Number(e.target.value) || 4 }))
                  }
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-2.5 py-1.5 font-mono text-xs"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-aero-text" htmlFor="pinn-width">
                  Neurons / Layer
                </label>
                <input
                  id="pinn-width"
                  type="number"
                  min={16}
                  max={256}
                  step={16}
                  value={config.neuronsPerLayer}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, neuronsPerLayer: Number(e.target.value) || 64 }))
                  }
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-2.5 py-1.5 font-mono text-xs"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-aero-text" htmlFor="pinn-colloc">
                  Collocation Points
                </label>
                <input
                  id="pinn-colloc"
                  type="number"
                  step={512}
                  value={config.collocationPoints}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, collocationPoints: Number(e.target.value) || 4096 }))
                  }
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-2.5 py-1.5 font-mono text-xs"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-aero-text" htmlFor="pinn-adam">
                  Adam Epochs
                </label>
                <input
                  id="pinn-adam"
                  type="number"
                  step={500}
                  value={config.adamEpochs}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, adamEpochs: Number(e.target.value) || 5000 }))
                  }
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
            </div>

            <div className="flex items-center justify-between border-t border-aero-border pt-3 text-xs">
              <span className="font-medium text-aero-text">
                Inverse Conductivity Discovery (k̂)
              </span>
              <input
                type="checkbox"
                checked={config.inverseEnabled}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, inverseEnabled: e.target.checked }))
                }
                aria-label="Enable inverse thermal conductivity discovery"
                className="h-4 w-4 accent-aero-primary"
              />
            </div>

            <button
              type="button"
              onClick={handleLaunchDemoRun}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-aero-primary px-4 py-2 text-sm font-medium text-aero-surface hover:bg-aero-forest"
            >
              <Play className="h-4 w-4" />
              Queue Demo Training Run
            </button>
          </div>

          <TrainingProgress run={latestRun} />
        </div>

        {/* Right: Training Loss History Chart */}
        <ChartCard
          title="Physics & Data Loss Convergence"
          subtitle="Log-scale multi-objective loss history across epochs"
          badge="DEMO"
          className="lg:col-span-7"
        >
          <div className="h-[460px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={DEMO_LOSS_CURVE} margin={{ top: 10, right: 16, left: 4, bottom: 8 }}>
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
                  formatter={(value: number) => value.toExponential(2)}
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
                  dataKey="totalLoss"
                  name="Total Loss"
                  stroke="#173D2D"
                  strokeWidth={2.4}
                  dot={{ r: 3 }}
                />
                <Line
                  type="monotone"
                  dataKey="physicsLoss"
                  name="Physics (PDE)"
                  stroke="#245C43"
                  strokeWidth={2}
                />
                <Line
                  type="monotone"
                  dataKey="dataLoss"
                  name="Data (Sensors)"
                  stroke="#B7CF83"
                  strokeWidth={2}
                />
                <Line
                  type="monotone"
                  dataKey="bcLoss"
                  name="Boundary (BC)"
                  stroke="#A8BCA5"
                  strokeWidth={1.75}
                  strokeDasharray="4 4"
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>
    </PageContainer>
  );
};
