import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, CheckCircle2 } from 'lucide-react';
import { PageContainer } from '../components/layout/PageContainer';
import { SimulationForm } from '../components/simulation/SimulationForm';
import { StatusBadge, statusToTone } from '../components/ui/StatusBadge';
import { useAeroTwinStore } from '../store/useAeroTwinStore';
import type { SimulationInput, SimulationRecord } from '../types/aerotwin';
import { formatScientific, formatTemp } from '../utils/units';

export const SimulationWorkspacePage: React.FC = () => {
  const { simulations, settings, temperatureUnit, runDemoSimulation } =
    useAeroTwinStore();
  const [lastCreated, setLastCreated] = useState<SimulationRecord>(simulations[0]);

  const handleRun = (input: SimulationInput) => {
    const created = runDemoSimulation(input);
    setLastCreated(created);
  };

  const alpha =
    lastCreated.thermalConductivity /
    (lastCreated.density * lastCreated.specificHeat);

  return (
    <PageContainer
      title="Simulation Workspace"
      subtitle="Configure 2D transient heat conduction parameters, boundary conditions, and material constants."
      demoNotice="Demo Simulation Service: Submitting this form runs an illustrative frontend preview calculation only. Full Crank-Nicolson FDM and DeepXDE PINN execution will connect via POST /api/v1/simulations."
    >
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7">
          <SimulationForm
            initialDefaults={{
              initialTempK: settings.defaultInitialTempK,
              boundaryTempK: settings.defaultBoundaryTempK,
              thermalConductivity: settings.defaultConductivity,
              density: settings.defaultDensity,
              specificHeat: settings.defaultSpecificHeat,
            }}
            onSubmit={handleRun}
          />
        </div>

        <div className="space-y-5 lg:col-span-5">
          {/* Parameter & Results Summary */}
          <div className="rounded-xl border border-aero-border bg-aero-surface p-5 shadow-card">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-aero-primary" />
                <h2 className="text-base font-semibold text-aero-text">
                  Simulation Status & Preview
                </h2>
              </div>
              <StatusBadge
                label={`${lastCreated.status} (DEMO)`}
                tone={statusToTone(lastCreated.status)}
              />
            </div>

            <div className="mt-4 rounded-lg border border-aero-border bg-aero-bg p-3.5">
              <div className="text-xs font-semibold text-aero-text">{lastCreated.name}</div>
              <div className="mt-1 text-[11px] text-aero-muted">
                Scenario: {lastCreated.scenarioType.replace('_', ' ')} · Duration:{' '}
                {lastCreated.durationSec}s
              </div>
            </div>

            <dl className="mt-4 grid grid-cols-2 gap-3 text-xs">
              <div className="rounded-lg border border-aero-border p-3">
                <dt className="text-aero-muted">Thermal Diffusivity α</dt>
                <dd className="mt-1 font-mono text-sm font-semibold text-aero-text tabular-nums">
                  {formatScientific(alpha)} m²/s
                </dd>
              </div>
              <div className="rounded-lg border border-aero-border p-3">
                <dt className="text-aero-muted">Preview Peak Tₘₐₓ</dt>
                <dd className="mt-1 font-mono text-sm font-semibold text-aero-forest tabular-nums">
                  {formatTemp(lastCreated.tMaxK, temperatureUnit)}
                </dd>
              </div>
              <div className="rounded-lg border border-aero-border p-3">
                <dt className="text-aero-muted">Preview Mean T</dt>
                <dd className="mt-1 font-mono text-sm font-semibold text-aero-text tabular-nums">
                  {formatTemp(lastCreated.tMeanK, temperatureUnit)}
                </dd>
              </div>
              <div className="rounded-lg border border-aero-border p-3">
                <dt className="text-aero-muted">Preview Min T</dt>
                <dd className="mt-1 font-mono text-sm font-semibold text-aero-text tabular-nums">
                  {formatTemp(lastCreated.tMinK, temperatureUnit)}
                </dd>
              </div>
            </dl>

            <div className="mt-4 flex justify-end">
              <Link
                to="/studio"
                className="inline-flex items-center gap-1.5 text-xs font-medium text-aero-primary hover:underline"
              >
                Inspect in Digital Twin Studio
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>
          </div>

          {/* Governing Equation Reference */}
          <div className="rounded-xl border border-aero-border bg-aero-sidebar p-5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-aero-muted">
              Governing PDE (2D MVP)
            </h3>
            <div className="mt-2 rounded-lg border border-aero-border bg-aero-surface px-3 py-2.5 font-mono text-xs text-aero-text">
              ρ · cₚ · ∂T/∂t = ∇·(k ∇T) + Q
            </div>
            <p className="mt-2 text-xs text-aero-muted">
              Constants validated strictly positive before dispatch. Inverse mode estimates effective k from sparse sensor data.
            </p>
          </div>
        </div>
      </div>
    </PageContainer>
  );
};
