import React, { useState } from 'react';
import { Check } from 'lucide-react';
import { PageContainer } from '../components/layout/PageContainer';
import { useAeroTwinStore } from '../store/useAeroTwinStore';
import type { TemperatureUnit } from '../types/aerotwin';

const PALETTE_SWATCHES = [
  { name: 'Background', hex: '#F7F6EF' },
  { name: 'Sidebar', hex: '#EFEEE4' },
  { name: 'Card', hex: '#FFFFFF' },
  { name: 'Primary', hex: '#245C43' },
  { name: 'Dark Forest', hex: '#173D2D' },
  { name: 'Sage', hex: '#A8BCA5' },
  { name: 'Soft Green', hex: '#E4EDE2' },
  { name: 'Accent', hex: '#B7CF83' },
];

export const SettingsPage: React.FC = () => {
  const { settings, updateSettings } = useAeroTwinStore();
  const [draft, setDraft] = useState(settings);
  const [saved, setSaved] = useState(false);

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    updateSettings(draft);
    setSaved(true);
    window.setTimeout(() => setSaved(false), 2000);
  };

  return (
    <PageContainer
      title="Settings"
      subtitle="Configure workspace metadata, temperature units, simulation defaults, and theme tokens."
    >
      <form onSubmit={handleSave} className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="space-y-6 lg:col-span-7">
          {/* Workspace Information */}
          <section className="rounded-xl border border-aero-border bg-aero-surface p-5 shadow-card space-y-4">
            <h2 className="text-base font-semibold text-aero-text">Workspace Information</h2>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-medium text-aero-text" htmlFor="set-ws">
                  Workspace Name
                </label>
                <input
                  id="set-ws"
                  type="text"
                  value={draft.workspaceName}
                  onChange={(e) => setDraft((d) => ({ ...d, workspaceName: e.target.value }))}
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-3 py-2 text-sm text-aero-text focus:border-aero-primary focus:outline-none"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-aero-text" htmlFor="set-org">
                  Engineering Organization
                </label>
                <input
                  id="set-org"
                  type="text"
                  value={draft.organization}
                  onChange={(e) => setDraft((d) => ({ ...d, organization: e.target.value }))}
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-3 py-2 text-sm text-aero-text focus:border-aero-primary focus:outline-none"
                />
              </div>
              <div className="sm:col-span-2">
                <label className="block text-xs font-medium text-aero-text" htmlFor="set-api">
                  FastAPI Backend URL (Ready for M1+)
                </label>
                <input
                  id="set-api"
                  type="url"
                  value={draft.apiBaseUrl}
                  onChange={(e) => setDraft((d) => ({ ...d, apiBaseUrl: e.target.value }))}
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-3 py-2 font-mono text-xs text-aero-text focus:border-aero-primary focus:outline-none"
                />
              </div>
            </div>
          </section>

          {/* Display Preferences & Units */}
          <section className="rounded-xl border border-aero-border bg-aero-surface p-5 shadow-card space-y-4">
            <h2 className="text-base font-semibold text-aero-text">
              Display Preferences & Units
            </h2>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-medium text-aero-text" htmlFor="set-unit">
                  Default Temperature Unit
                </label>
                <select
                  id="set-unit"
                  value={draft.defaultUnit}
                  onChange={(e) =>
                    setDraft((d) => ({ ...d, defaultUnit: e.target.value as TemperatureUnit }))
                  }
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-3 py-2 text-sm text-aero-text"
                >
                  <option value="K">Kelvin (K) — SI Standard</option>
                  <option value="C">Celsius (°C)</option>
                </select>
              </div>

              <div className="flex flex-col justify-end space-y-2 text-xs">
                <label className="flex items-center justify-between rounded-lg border border-aero-border bg-aero-bg px-3 py-2">
                  <span className="font-medium text-aero-text">Compact Data Tables</span>
                  <input
                    type="checkbox"
                    checked={draft.compactTables}
                    onChange={(e) =>
                      setDraft((d) => ({ ...d, compactTables: e.target.checked }))
                    }
                    className="h-4 w-4 accent-aero-primary"
                  />
                </label>
                <label className="flex items-center justify-between rounded-lg border border-aero-border bg-aero-bg px-3 py-2">
                  <span className="font-medium text-aero-text">Show Demo Mode Notices</span>
                  <input
                    type="checkbox"
                    checked={draft.showDemoBanners}
                    onChange={(e) =>
                      setDraft((d) => ({ ...d, showDemoBanners: e.target.checked }))
                    }
                    className="h-4 w-4 accent-aero-primary"
                  />
                </label>
              </div>
            </div>
          </section>

          {/* Simulation Defaults */}
          <section className="rounded-xl border border-aero-border bg-aero-surface p-5 shadow-card space-y-4">
            <h2 className="text-base font-semibold text-aero-text">
              Simulation Material & Thermal Defaults
            </h2>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div>
                <label className="block text-xs font-medium text-aero-text" htmlFor="def-t0">
                  Initial T₀ (K)
                </label>
                <input
                  id="def-t0"
                  type="number"
                  value={draft.defaultInitialTempK}
                  onChange={(e) =>
                    setDraft((d) => ({ ...d, defaultInitialTempK: Number(e.target.value) || 600 }))
                  }
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-3 py-1.5 font-mono text-sm"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-aero-text" htmlFor="def-k">
                  Conductivity k (W/m·K)
                </label>
                <input
                  id="def-k"
                  type="number"
                  step="0.1"
                  value={draft.defaultConductivity}
                  onChange={(e) =>
                    setDraft((d) => ({ ...d, defaultConductivity: Number(e.target.value) || 11.4 }))
                  }
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-3 py-1.5 font-mono text-sm"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-aero-text" htmlFor="def-rho">
                  Density ρ (kg/m³)
                </label>
                <input
                  id="def-rho"
                  type="number"
                  value={draft.defaultDensity}
                  onChange={(e) =>
                    setDraft((d) => ({ ...d, defaultDensity: Number(e.target.value) || 8190 }))
                  }
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-3 py-1.5 font-mono text-sm"
                />
              </div>
            </div>

            <div className="flex items-center justify-end gap-3 border-t border-aero-border pt-4">
              {saved && (
                <span className="inline-flex items-center gap-1 text-xs font-medium text-aero-primary">
                  <Check className="h-3.5 w-3.5" />
                  Preferences saved
                </span>
              )}
              <button
                type="submit"
                className="rounded-lg bg-aero-primary px-4 py-2 text-sm font-medium text-aero-surface hover:bg-aero-forest"
              >
                Save Preferences
              </button>
            </div>
          </section>
        </div>

        {/* Right: Theme Information */}
        <div className="lg:col-span-5">
          <section className="rounded-xl border border-aero-border bg-aero-surface p-5 shadow-card space-y-4">
            <h2 className="text-base font-semibold text-aero-text">Theme Information</h2>
            <p className="text-xs text-aero-muted">
              AeroTwin Aerospace Engineering Design System — Warm Technical Cream & Forest Green palette (`docs/UI_UX_GUIDELINES.md`).
            </p>
            <div className="grid grid-cols-2 gap-2.5">
              {PALETTE_SWATCHES.map((sw) => (
                <div
                  key={sw.hex}
                  className="flex items-center gap-2.5 rounded-lg border border-aero-border bg-aero-bg p-2"
                >
                  <span
                    className="h-7 w-7 shrink-0 rounded-md border border-aero-border"
                    style={{ backgroundColor: sw.hex }}
                  />
                  <div className="min-w-0">
                    <div className="truncate text-xs font-medium text-aero-text">{sw.name}</div>
                    <div className="font-mono text-[11px] text-aero-muted">{sw.hex}</div>
                  </div>
                </div>
              ))}
            </div>
          </section>
        </div>
      </form>
    </PageContainer>
  );
};
