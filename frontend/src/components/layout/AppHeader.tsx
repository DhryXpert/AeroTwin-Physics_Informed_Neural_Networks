import React, { useState } from 'react';
import { useLocation } from 'react-router-dom';
import { Bell, ChevronRight, Menu, Search, User } from 'lucide-react';
import { useAeroTwinStore } from '../../store/useAeroTwinStore';

const ROUTE_META: Record<string, { title: string; section: string }> = {
  '/': { title: 'Overview Dashboard', section: 'Workspace' },
  '/studio': { title: 'Digital Twin Studio', section: 'Workspace' },
  '/simulations': { title: 'Simulation Workspace', section: 'Workspace' },
  '/pinn-lab': { title: 'PINN Laboratory', section: 'SciML & Data' },
  '/datasets': { title: 'Dataset Explorer', section: 'SciML & Data' },
  '/sensors': { title: 'Sensor Monitoring', section: 'SciML & Data' },
  '/analytics': { title: 'Analytics & Benchmarking', section: 'Analysis' },
  '/history': { title: 'Training History', section: 'Analysis' },
  '/settings': { title: 'Settings', section: 'System' },
};

export const AppHeader: React.FC = () => {
  const location = useLocation();
  const [notifOpen, setNotifOpen] = useState(false);

  const {
    projects,
    activeProjectId,
    setActiveProjectId,
    searchQuery,
    setSearchQuery,
    temperatureUnit,
    toggleTemperatureUnit,
    setMobileNavOpen,
  } = useAeroTwinStore();

  const meta = ROUTE_META[location.pathname] ?? {
    title: 'AeroTwin',
    section: 'Workspace',
  };

  return (
    <header className="sticky top-0 z-30 flex h-14 shrink-0 items-center justify-between gap-3 border-b border-aero-border bg-aero-surface px-4 sm:px-6">
      {/* Left: Mobile toggle + Breadcrumb & Page Title */}
      <div className="flex min-w-0 items-center gap-3">
        <button
          type="button"
          onClick={() => setMobileNavOpen(true)}
          aria-label="Open navigation menu"
          className="rounded-lg border border-aero-border p-1.5 text-aero-text hover:bg-aero-bg lg:hidden"
        >
          <Menu className="h-4 w-4" />
        </button>

        <div className="min-w-0">
          <div className="hidden items-center gap-1 text-[11px] font-medium text-aero-muted sm:flex">
            <span>AeroTwin</span>
            <ChevronRight className="h-3 w-3" />
            <span>{meta.section}</span>
          </div>
          <div className="truncate text-sm font-semibold text-aero-text">{meta.title}</div>
        </div>
      </div>

      {/* Right: Project Selector, Search, Unit Toggle, Notifications, Profile */}
      <div className="flex items-center gap-2 sm:gap-3">
        <div className="hidden md:block">
          <label htmlFor="project-selector" className="sr-only">
            Active Project
          </label>
          <select
            id="project-selector"
            value={activeProjectId}
            onChange={(e) => setActiveProjectId(e.target.value)}
            className="h-8 rounded-lg border border-aero-border bg-aero-bg px-2.5 text-xs font-medium text-aero-text focus:border-aero-primary focus:outline-none"
          >
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.code} — {p.name}
              </option>
            ))}
          </select>
        </div>

        <div className="relative hidden sm:block">
          <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-aero-muted" />
          <input
            type="search"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Filter runs, datasets..."
            aria-label="Filter workspace records"
            className="h-8 w-44 rounded-lg border border-aero-border bg-aero-bg pl-8 pr-2.5 text-xs text-aero-text placeholder:text-aero-muted focus:w-56 focus:border-aero-primary focus:bg-aero-surface focus:outline-none transition-all duration-150"
          />
        </div>

        <button
          type="button"
          onClick={toggleTemperatureUnit}
          title="Toggle temperature units (Kelvin / Celsius)"
          className="h-8 rounded-lg border border-aero-border bg-aero-bg px-2.5 font-mono text-xs font-medium text-aero-forest hover:border-aero-sage hover:bg-aero-soft"
        >
          °{temperatureUnit}
        </button>

        <div className="relative">
          <button
            type="button"
            onClick={() => setNotifOpen((o) => !o)}
            aria-label="Notifications"
            className="relative flex h-8 w-8 items-center justify-center rounded-lg border border-aero-border bg-aero-bg text-aero-text hover:border-aero-sage hover:bg-aero-soft"
          >
            <Bell className="h-4 w-4" />
            <span className="absolute right-1.5 top-1.5 h-1.5 w-1.5 rounded-full bg-aero-primary" />
          </button>

          {notifOpen && (
            <div className="absolute right-0 mt-2 w-72 rounded-xl border border-aero-border bg-aero-surface p-3 shadow-card">
              <div className="flex items-center justify-between border-b border-aero-border pb-2">
                <span className="text-xs font-semibold text-aero-text">Workspace Activity (Demo)</span>
                <button
                  type="button"
                  onClick={() => setNotifOpen(false)}
                  className="text-[11px] text-aero-muted hover:text-aero-text"
                >
                  Close
                </button>
              </div>
              <ul className="mt-2 space-y-2 text-xs">
                <li className="rounded-lg bg-aero-bg p-2">
                  <div className="font-medium text-aero-text">Inverse-k-Discovery running</div>
                  <div className="text-[11px] text-aero-muted">Demo epoch 6,400 / 10,000 · k̂ = 10.94</div>
                </li>
                <li className="rounded-lg bg-aero-bg p-2">
                  <div className="font-medium text-aero-text">Frontend Demo Mode Active</div>
                  <div className="text-[11px] text-aero-muted">FastAPI backend integration pending M1–M3</div>
                </li>
              </ul>
            </div>
          )}
        </div>

        <div className="flex items-center gap-2 rounded-lg border border-aero-border bg-aero-bg px-2.5 py-1">
          <div className="flex h-6 w-6 items-center justify-center rounded-full bg-aero-primary text-aero-surface">
            <User className="h-3.5 w-3.5" />
          </div>
          <span className="hidden text-xs font-medium text-aero-text xl:inline">
            Thermal Eng.
          </span>
        </div>
      </div>
    </header>
  );
};
