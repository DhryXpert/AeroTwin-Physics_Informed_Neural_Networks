import React, { useState } from 'react';
import { Play } from 'lucide-react';
import { DEMO_GEOMETRIES } from '../../services/demoData';
import type { ScenarioType, SimulationInput } from '../../types/aerotwin';

interface SimulationFormProps {
  initialDefaults: Partial<SimulationInput>;
  onSubmit: (input: SimulationInput) => void;
}

export const SimulationForm: React.FC<SimulationFormProps> = ({
  initialDefaults,
  onSubmit,
}) => {
  const [form, setForm] = useState<SimulationInput>({
    name: initialDefaults.name ?? 'Blade-Transient-Demo-01',
    geometryId: initialDefaults.geometryId ?? DEMO_GEOMETRIES[0].id,
    scenarioType: initialDefaults.scenarioType ?? 'forward_transient',
    initialTempK: initialDefaults.initialTempK ?? 600,
    boundaryTempK: initialDefaults.boundaryTempK ?? 1350,
    coolingTempK: initialDefaults.coolingTempK ?? 650,
    thermalConductivity: initialDefaults.thermalConductivity ?? 11.4,
    density: initialDefaults.density ?? 8190,
    specificHeat: initialDefaults.specificHeat ?? 435,
    heatSource: initialDefaults.heatSource ?? 0,
    durationSec: initialDefaults.durationSec ?? 30,
  });

  const [errors, setErrors] = useState<Partial<Record<keyof SimulationInput, string>>>({});

  const validate = (): boolean => {
    const next: Partial<Record<keyof SimulationInput, string>> = {};
    if (!form.name.trim() || form.name.trim().length < 3) {
      next.name = 'Simulation name must be at least 3 characters.';
    }
    if (form.initialTempK <= 0 || form.initialTempK > 3000) {
      next.initialTempK = 'Initial temperature must be between 1 and 3000 K.';
    }
    if (form.boundaryTempK <= 0 || form.boundaryTempK > 3500) {
      next.boundaryTempK = 'Boundary temperature must be between 1 and 3500 K.';
    }
    if (form.thermalConductivity <= 0) {
      next.thermalConductivity = 'Conductivity k must be strictly positive (> 0).';
    }
    if (form.density <= 0) {
      next.density = 'Density ρ must be strictly positive (> 0).';
    }
    if (form.specificHeat <= 0) {
      next.specificHeat = 'Specific heat cp must be strictly positive (> 0).';
    }
    if (form.durationSec <= 0 || form.durationSec > 3600) {
      next.durationSec = 'Duration must be between 0.1 and 3600 s.';
    }
    setErrors(next);
    return Object.keys(next).length === 0;
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (validate()) {
      onSubmit(form);
    }
  };

  const setNum = (field: keyof SimulationInput, raw: string) => {
    const val = Number(raw);
    setForm((prev) => ({ ...prev, [field]: Number.isNaN(val) ? 0 : val }));
  };

  const inputClass =
    'mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-3 py-2 font-mono text-sm text-aero-text focus:border-aero-primary focus:bg-aero-surface focus:outline-none';

  return (
    <form
      onSubmit={handleSubmit}
      className="rounded-xl border border-aero-border bg-aero-surface p-5 shadow-card"
      noValidate
    >
      <div className="mb-4 flex items-center justify-between">
        <div>
          <h2 className="text-base font-semibold text-aero-text">
            Thermal Simulation Parameters
          </h2>
          <p className="text-xs text-aero-muted">
            2D transient heat conduction inputs (demo solver mode)
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div className="sm:col-span-2">
          <label className="block text-xs font-medium text-aero-text" htmlFor="sim-name">
            Simulation Name
          </label>
          <input
            id="sim-name"
            type="text"
            value={form.name}
            onChange={(e) => setForm((p) => ({ ...p, name: e.target.value }))}
            className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-3 py-2 text-sm text-aero-text focus:border-aero-primary focus:bg-aero-surface focus:outline-none"
          />
          {errors.name && <p className="mt-1 text-xs text-[#8B2626]">{errors.name}</p>}
        </div>

        <div>
          <label className="block text-xs font-medium text-aero-text" htmlFor="sim-geom">
            Geometry Selection
          </label>
          <select
            id="sim-geom"
            value={form.geometryId}
            onChange={(e) => setForm((p) => ({ ...p, geometryId: e.target.value }))}
            className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-3 py-2 text-sm text-aero-text focus:border-aero-primary focus:bg-aero-surface focus:outline-none"
          >
            {DEMO_GEOMETRIES.map((g) => (
              <option key={g.id} value={g.id}>
                {g.name}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-xs font-medium text-aero-text" htmlFor="sim-scenario">
            Engineering Scenario
          </label>
          <select
            id="sim-scenario"
            value={form.scenarioType}
            onChange={(e) =>
              setForm((p) => ({ ...p, scenarioType: e.target.value as ScenarioType }))
            }
            className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-3 py-2 text-sm text-aero-text focus:border-aero-primary focus:bg-aero-surface focus:outline-none"
          >
            <option value="forward_transient">Scenario 1: Transient Propagation</option>
            <option value="sparse_sensor">Scenario 2: Sparse Sensor Prediction</option>
            <option value="inverse_conductivity">Scenario 3: Inverse Conductivity k</option>
          </select>
        </div>

        <div>
          <label className="block text-xs font-medium text-aero-text" htmlFor="sim-t0">
            Initial Temperature T₀ (K)
          </label>
          <input
            id="sim-t0"
            type="number"
            step="1"
            value={form.initialTempK}
            onChange={(e) => setNum('initialTempK', e.target.value)}
            className={inputClass}
          />
          {errors.initialTempK && (
            <p className="mt-1 text-xs text-[#8B2626]">{errors.initialTempK}</p>
          )}
        </div>

        <div>
          <label className="block text-xs font-medium text-aero-text" htmlFor="sim-tbc">
            Boundary Temperature T∞ (K)
          </label>
          <input
            id="sim-tbc"
            type="number"
            step="1"
            value={form.boundaryTempK}
            onChange={(e) => setNum('boundaryTempK', e.target.value)}
            className={inputClass}
          />
          {errors.boundaryTempK && (
            <p className="mt-1 text-xs text-[#8B2626]">{errors.boundaryTempK}</p>
          )}
        </div>

        <div>
          <label className="block text-xs font-medium text-aero-text" htmlFor="sim-k">
            Thermal Conductivity k (W/m·K)
          </label>
          <input
            id="sim-k"
            type="number"
            step="0.1"
            value={form.thermalConductivity}
            onChange={(e) => setNum('thermalConductivity', e.target.value)}
            className={inputClass}
          />
          {errors.thermalConductivity && (
            <p className="mt-1 text-xs text-[#8B2626]">{errors.thermalConductivity}</p>
          )}
        </div>

        <div>
          <label className="block text-xs font-medium text-aero-text" htmlFor="sim-rho">
            Density ρ (kg/m³)
          </label>
          <input
            id="sim-rho"
            type="number"
            step="10"
            value={form.density}
            onChange={(e) => setNum('density', e.target.value)}
            className={inputClass}
          />
          {errors.density && <p className="mt-1 text-xs text-[#8B2626]">{errors.density}</p>}
        </div>

        <div>
          <label className="block text-xs font-medium text-aero-text" htmlFor="sim-cp">
            Specific Heat cp (J/kg·K)
          </label>
          <input
            id="sim-cp"
            type="number"
            step="1"
            value={form.specificHeat}
            onChange={(e) => setNum('specificHeat', e.target.value)}
            className={inputClass}
          />
          {errors.specificHeat && (
            <p className="mt-1 text-xs text-[#8B2626]">{errors.specificHeat}</p>
          )}
        </div>

        <div>
          <label className="block text-xs font-medium text-aero-text" htmlFor="sim-q">
            Heat Source Q (W/m³)
          </label>
          <input
            id="sim-q"
            type="number"
            step="100"
            value={form.heatSource}
            onChange={(e) => setNum('heatSource', e.target.value)}
            className={inputClass}
          />
        </div>

        <div className="sm:col-span-2">
          <label className="block text-xs font-medium text-aero-text" htmlFor="sim-dur">
            Simulation Duration (s)
          </label>
          <input
            id="sim-dur"
            type="number"
            step="1"
            value={form.durationSec}
            onChange={(e) => setNum('durationSec', e.target.value)}
            className={inputClass}
          />
          {errors.durationSec && (
            <p className="mt-1 text-xs text-[#8B2626]">{errors.durationSec}</p>
          )}
        </div>
      </div>

      <div className="mt-5 flex items-center justify-between border-t border-aero-border pt-4">
        <span className="text-xs text-aero-muted">
          Executes local demo preview service (no backend call yet)
        </span>
        <button
          type="submit"
          className="inline-flex items-center gap-2 rounded-lg bg-aero-primary px-4 py-2 text-sm font-medium text-aero-surface transition-colors hover:bg-aero-forest"
        >
          <Play className="h-4 w-4" />
          Run Simulation (Demo)
        </button>
      </div>
    </form>
  );
};
