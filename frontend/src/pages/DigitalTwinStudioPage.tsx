import React, { useEffect, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import { PageContainer } from '../components/layout/PageContainer';
import { TemperatureLegend } from '../components/twin/TemperatureLegend';
import { TurbineViewer } from '../components/twin/TurbineViewer';
import { StatusBadge } from '../components/ui/StatusBadge';
import { useAeroTwinStore } from '../store/useAeroTwinStore';
import { formatTemp } from '../utils/units';

export const DigitalTwinStudioPage: React.FC = () => {
  const { simulations, activeSimulationId, setActiveSimulationId, temperatureUnit } =
    useAeroTwinStore();

  const activeSim =
    simulations.find((s) => s.id === activeSimulationId) ?? simulations[0];

  const [timeSec, setTimeSec] = useState(15);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<0.5 | 1 | 2>(1);
  const [showGrid, setShowGrid] = useState(true);
  const [wireframe, setWireframe] = useState(false);
  const [hotspotScale, setHotspotScale] = useState(1.0);

  const maxTimeSec = activeSim?.durationSec ?? 30;

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      setTimeSec((prev) => {
        const next = prev + 0.5 * speed;
        return next > maxTimeSec ? 0 : next;
      });
    }, 180);
    return () => window.clearInterval(timer);
  }, [playing, speed, maxTimeSec]);

  const timeFrac = maxTimeSec > 0 ? timeSec / maxTimeSec : 0;
  const currentMaxK =
    activeSim.initialTempK +
    (activeSim.tMaxK - activeSim.initialTempK) * Math.sqrt(Math.max(0.05, timeFrac)) * hotspotScale;

  return (
    <PageContainer
      title="Digital Twin Studio"
      subtitle="Interactive 3D turbine blade thermal field inspection and transient time-series playback."
      demoNotice="DEMO Visualization: Rendering procedural twisted blade geometry with a configurable demonstration thermal field until CAD meshes and FastAPI PINN inference are connected."
    >
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: 3D Viewport + Playback */}
        <div className="space-y-4 lg:col-span-8">
          <TurbineViewer
            timeSec={timeSec}
            maxTimeSec={maxTimeSec}
            tMinK={activeSim.tMinK}
            tMaxK={activeSim.tMaxK}
            showGrid={showGrid}
            wireframe={wireframe}
            hotspotScale={hotspotScale}
            heightClass="h-[460px]"
          />

          {/* Time-Series Playback Bar */}
          <div className="rounded-xl border border-aero-border bg-aero-surface p-4 shadow-card">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setPlaying((p) => !p)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-aero-primary px-3 py-1.5 text-xs font-medium text-aero-surface hover:bg-aero-forest"
                >
                  {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {playing ? 'Pause' : 'Play'}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPlaying(false);
                    setTimeSec(0);
                  }}
                  className="inline-flex items-center gap-1 rounded-lg border border-aero-border bg-aero-bg px-2.5 py-1.5 text-xs font-medium text-aero-text hover:bg-aero-soft"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Reset
                </button>
              </div>

              <div className="flex items-center gap-1.5">
                {([0.5, 1, 2] as const).map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => setSpeed(s)}
                    className={`rounded-md px-2 py-1 font-mono text-xs ${
                      speed === s
                        ? 'bg-aero-soft font-semibold text-aero-forest'
                        : 'text-aero-muted hover:bg-aero-bg'
                    }`}
                  >
                    {s}x
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-3 flex items-center gap-3">
              <span className="font-mono text-xs text-aero-muted tabular-nums">0.0s</span>
              <input
                type="range"
                min={0}
                max={maxTimeSec}
                step={0.5}
                value={timeSec}
                onChange={(e) => setTimeSec(Number(e.target.value))}
                aria-label="Simulation playback time"
                className="h-2 flex-1 cursor-pointer accent-aero-primary"
              />
              <span className="font-mono text-xs font-medium text-aero-text tabular-nums">
                {timeSec.toFixed(1)}s / {maxTimeSec}s
              </span>
            </div>
          </div>
        </div>

        {/* Right: Field Controls & Telemetry Inspector */}
        <div className="space-y-4 lg:col-span-4">
          <TemperatureLegend tMinK={activeSim.tMinK} tMaxK={activeSim.tMaxK} />

          <div className="rounded-xl border border-aero-border bg-aero-surface p-5 shadow-card space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-aero-text">Studio Configuration</h2>
              <StatusBadge label="DEMO" tone="demo" />
            </div>

            <div>
              <label className="block text-xs font-medium text-aero-text" htmlFor="studio-sim">
                Active Simulation Field
              </label>
              <select
                id="studio-sim"
                value={activeSim.id}
                onChange={(e) => {
                  setActiveSimulationId(e.target.value);
                  setTimeSec(0);
                }}
                className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-3 py-2 text-xs text-aero-text focus:border-aero-primary focus:outline-none"
              >
                {simulations.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="hotspot-scale" className="font-medium text-aero-text">
                  Demo Thermal Intensity Scale
                </label>
                <span className="font-mono text-aero-muted">{hotspotScale.toFixed(2)}x</span>
              </div>
              <input
                id="hotspot-scale"
                type="range"
                min={0.6}
                max={1.3}
                step={0.05}
                value={hotspotScale}
                onChange={(e) => setHotspotScale(Number(e.target.value))}
                className="mt-1.5 w-full accent-aero-primary"
              />
            </div>

            <div className="flex items-center justify-between border-t border-aero-border pt-3 text-xs">
              <span className="font-medium text-aero-text">Reference Grid</span>
              <button
                type="button"
                onClick={() => setShowGrid((g) => !g)}
                className={`rounded-md px-2.5 py-1 font-medium ${
                  showGrid
                    ? 'bg-aero-soft text-aero-forest'
                    : 'bg-aero-sidebar text-aero-muted'
                }`}
              >
                {showGrid ? 'Visible' : 'Hidden'}
              </button>
            </div>

            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-aero-text">Mesh Wireframe</span>
              <button
                type="button"
                onClick={() => setWireframe((w) => !w)}
                className={`rounded-md px-2.5 py-1 font-medium ${
                  wireframe
                    ? 'bg-aero-soft text-aero-forest'
                    : 'bg-aero-sidebar text-aero-muted'
                }`}
              >
                {wireframe ? 'Enabled' : 'Solid'}
              </button>
            </div>

            <div className="space-y-2 border-t border-aero-border pt-3 text-xs">
              <div className="flex justify-between">
                <span className="text-aero-muted">Instantaneous Peak (Demo)</span>
                <span className="font-mono font-semibold text-aero-text tabular-nums">
                  {formatTemp(currentMaxK, temperatureUnit)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-aero-muted">Conductivity k</span>
                <span className="font-mono text-aero-text tabular-nums">
                  {activeSim.thermalConductivity} W/(m·K)
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-aero-muted">Boundary T∞</span>
                <span className="font-mono text-aero-text tabular-nums">
                  {formatTemp(activeSim.boundaryTempK, temperatureUnit)}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </PageContainer>
  );
};
