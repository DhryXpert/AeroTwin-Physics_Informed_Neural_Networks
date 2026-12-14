import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  Box,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Database,
  History,
  LayoutDashboard,
  Settings,
  Sliders,
  X,
} from 'lucide-react';
import { useAeroTwinStore } from '../../store/useAeroTwinStore';

interface NavItem {
  to: string;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  group: 'Workspace' | 'SciML & Data' | 'Analysis' | 'System';
}

const NAV_ITEMS: NavItem[] = [
  { to: '/', label: 'Overview', icon: LayoutDashboard, group: 'Workspace' },
  { to: '/studio', label: 'Digital Twin Studio', icon: Box, group: 'Workspace' },
  { to: '/simulations', label: 'Simulation Workspace', icon: Sliders, group: 'Workspace' },
  { to: '/pinn-lab', label: 'PINN Laboratory', icon: Cpu, group: 'SciML & Data' },
  { to: '/datasets', label: 'Dataset Explorer', icon: Database, group: 'SciML & Data' },
  { to: '/sensors', label: 'Sensor Monitoring', icon: Activity, group: 'SciML & Data' },
  { to: '/analytics', label: 'Analytics', icon: BarChart3, group: 'Analysis' },
  { to: '/history', label: 'Training History', icon: History, group: 'Analysis' },
  { to: '/settings', label: 'Settings', icon: Settings, group: 'System' },
];

const GROUPS: NavItem['group'][] = ['Workspace', 'SciML & Data', 'Analysis', 'System'];

export const AppSidebar: React.FC = () => {
  const { sidebarCollapsed, toggleSidebar, mobileNavOpen, setMobileNavOpen } =
    useAeroTwinStore();

  const renderNavLinks = (collapsed: boolean) => (
    <nav className="flex-1 space-y-5 overflow-y-auto px-3 py-4" aria-label="Primary Navigation">
      {GROUPS.map((group) => {
        const items = NAV_ITEMS.filter((item) => item.group === group);
        return (
          <div key={group}>
            {!collapsed && (
              <div className="mb-1.5 px-2.5 text-[10px] font-semibold uppercase tracking-widest text-aero-muted">
                {group}
              </div>
            )}
            <ul className="space-y-1">
              {items.map((item) => {
                const Icon = item.icon;
                return (
                  <li key={item.to}>
                    <NavLink
                      to={item.to}
                      end={item.to === '/'}
                      onClick={() => setMobileNavOpen(false)}
                      title={collapsed ? item.label : undefined}
                      className={({ isActive }) =>
                        `group relative flex items-center gap-3 rounded-lg px-2.5 py-2 text-sm font-medium transition-colors duration-150 ${
                          isActive
                            ? 'bg-aero-soft text-aero-forest'
                            : 'text-aero-text/80 hover:bg-aero-bg/70 hover:text-aero-text'
                        } ${collapsed ? 'justify-center' : ''}`
                      }
                    >
                      {({ isActive }) => (
                        <>
                          {isActive && (
                            <span className="absolute left-0 top-1.5 bottom-1.5 w-[3px] rounded-r bg-aero-primary" />
                          )}
                          <Icon
                            className={`h-4 w-4 shrink-0 ${
                              isActive
                                ? 'text-aero-primary'
                                : 'text-aero-muted group-hover:text-aero-text'
                            }`}
                          />
                          {!collapsed && <span className="truncate">{item.label}</span>}
                        </>
                      )}
                    </NavLink>
                  </li>
                );
              })}
            </ul>
          </div>
        );
      })}
    </nav>
  );

  return (
    <>
      {/* Desktop Sidebar */}
      <aside
        className={`hidden shrink-0 flex-col border-r border-aero-border bg-aero-sidebar transition-all duration-200 lg:flex ${
          sidebarCollapsed ? 'w-[68px]' : 'w-[248px]'
        }`}
      >
        <div
          className={`flex h-14 items-center border-b border-aero-border px-3.5 ${
            sidebarCollapsed ? 'justify-center' : 'justify-between'
          }`}
        >
          <div className="flex items-center gap-2.5 overflow-hidden">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-aero-forest text-aero-surface">
              <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M4 16C7 8 13 5 20 6C16 12 12 16 4 16Z" />
                <path d="M7 18C11 18 15 16 19 12" />
              </svg>
            </div>
            {!sidebarCollapsed && (
              <div className="leading-tight">
                <div className="text-sm font-semibold tracking-tight text-aero-forest">
                  AeroTwin
                </div>
                <div className="text-[10px] font-medium uppercase tracking-wider text-aero-muted">
                  SciML Thermal
                </div>
              </div>
            )}
          </div>

          {!sidebarCollapsed && (
            <button
              type="button"
              onClick={toggleSidebar}
              aria-label="Collapse sidebar"
              className="rounded-md p-1 text-aero-muted hover:bg-aero-bg hover:text-aero-text"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
          )}
        </div>

        {renderNavLinks(sidebarCollapsed)}

        <div className="border-t border-aero-border p-3">
          {sidebarCollapsed ? (
            <button
              type="button"
              onClick={toggleSidebar}
              aria-label="Expand sidebar"
              className="flex w-full items-center justify-center rounded-lg p-2 text-aero-muted hover:bg-aero-bg hover:text-aero-text"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          ) : (
            <div className="rounded-lg border border-aero-border bg-aero-bg px-3 py-2 text-[11px] text-aero-muted">
              <div className="flex items-center justify-between font-medium text-aero-text">
                <span>2D Heat PINN</span>
                <span className="rounded bg-aero-soft px-1.5 py-0.5 font-mono text-[10px] text-aero-forest">
                  DEMO
                </span>
              </div>
              <div className="mt-0.5">Branch: SAHIL · Frontend v0.1</div>
            </div>
          )}
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-aero-forest/30"
            onClick={() => setMobileNavOpen(false)}
          />
          <aside className="relative z-10 flex w-64 flex-col border-r border-aero-border bg-aero-sidebar">
            <div className="flex h-14 items-center justify-between border-b border-aero-border px-4">
              <span className="text-sm font-semibold text-aero-forest">AeroTwin</span>
              <button
                type="button"
                onClick={() => setMobileNavOpen(false)}
                aria-label="Close navigation menu"
                className="rounded-md p-1 text-aero-muted hover:bg-aero-bg hover:text-aero-text"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            {renderNavLinks(false)}
          </aside>
        </div>
      )}
    </>
  );
};
