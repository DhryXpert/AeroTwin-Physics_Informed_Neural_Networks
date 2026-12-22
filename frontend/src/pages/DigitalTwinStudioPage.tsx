import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AlertTriangle, Pause, Play, RefreshCw, RotateCcw } from 'lucide-react';
import { aeroApi, type PredictGridResponse } from '../api/client';
import { PageContainer } from '../components/layout/PageContainer';
import { TemperatureLegend } from '../components/twin/TemperatureLegend';
import { TurbineViewer, type LiveThermalField } from '../components/twin/TurbineViewer';
import { StatusBadge } from '../components/ui/StatusBadge';
import { useAeroTwinStore } from '../store/useAeroTwinStore';
import { formatTemp } from '../utils/units';

interface ExperimentOption {
  experiment_id: string;
}

interface GeometryMeta {
  name: string;
  source_label: string;
  chord_m: number;
}

export const DigitalTwinStudioPage: React.FC = () => {
  const { temperatureUnit } = useAeroTwinStore();

  const [backendConnected, setBackendConnected] = useState(false);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [experiments, setExperiments] = useState<ExperimentOption[]>([]);
  const [geometryMeta, setGeometryMeta] = useState<GeometryMeta | null>(null);
  const [selectedExperimentId, setSelectedExperimentId] = useState<string>('');
  const [maxTimeSec, setMaxTimeSec] = useState(10);

  const [timeSec, setTimeSec] = useState(2.0);
  const [timeStep, setTimeStep] = useState(0.5);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<0.5 | 1 | 2>(1);

  const [scaleMinK, setScaleMinK] = useState(600);
  const [scaleMaxK, setScaleMaxK] = useState(900);
  const [showGrid, setShowGrid] = useState(true);
  const [wireframe, setWireframe] = useState(false);

  const [predicting, setPredicting] = useState(false);
  const [gridData, setGridData] = useState<PredictGridResponse | null>(null);
  const debounceRef = useRef<number | null>(null);

  const connectBackend = useCallback(async () => {
    setBackendError(null);
    try {
      const health = await aeroApi.getHealth();
      if (!health.model_loaded || !health.active_experiment_id) {
        setBackendConnected(false);
        setBackendError('FastAPI backend is running, but no trained PINN checkpoint is loaded.');
        return;
      }
      const expList = await aeroApi.listExperiments();
      setExperiments((expList.experiments as ExperimentOption[]) ?? []);
      setSelectedExperimentId(health.active_experiment_id);

      aeroApi
        .listGeometries()
        .then((gRes) => {
          const first = (gRes.geometries as GeometryMeta[] | undefined)?.[0] ?? null;
          setGeometryMeta(first);
        })
        .catch(() => {
          setGeometryMeta(null);
        });

      const info = await aeroApi.getModelInfo(health.active_experiment_id);
      const norm = info.normalization as { t_max?: number } | undefined;
      if (norm?.t_max && Number.isFinite(norm.t_max)) {
        setMaxTimeSec(norm.t_max);
      }
      setBackendConnected(true);
    } catch (err) {
      setBackendConnected(false);
      setGridData(null);
      setBackendError(
        err instanceof Error
          ? `FastAPI backend unavailable (${err.message}). Start uvicorn on port 8000 for live PINN inference.`
          : 'FastAPI backend unavailable.',
      );
    }
  }, []);

  useEffect(() => {
    void connectBackend();
  }, [connectBackend]);

  const fetchPrediction = useCallback(
    async (tVal: number, expId: string) => {
      if (!backendConnected || !expId) return;
      setPredicting(true);
      try {
        const res = await aeroApi.predictGrid({
          nx: 31,
          ny: 31,
          time_sec: tVal,
          experiment_id: expId,
        });
        setGridData(res);
        setBackendError(null);
      } catch (err) {
        setBackendError(err instanceof Error ? err.message : 'Prediction request failed.');
      } finally {
        setPredicting(false);
      }
    },
    [backendConnected],
  );

  // Refresh domain t_max whenever the active experiment changes
  useEffect(() => {
    if (!backendConnected || !selectedExperimentId) return;
    let cancelled = false;
    aeroApi
      .getModelInfo(selectedExperimentId)
      .then((info) => {
        if (cancelled) return;
        const norm = info.normalization as { t_max?: number } | undefined;
        if (norm?.t_max && Number.isFinite(norm.t_max)) {
          setMaxTimeSec(norm.t_max);
          setTimeSec((prev) => Math.min(prev, norm.t_max!));
        }
      })
      .catch(() => {
        // Error state will be surfaced by prediction fetch if backend drops
      });
    return () => {
      cancelled = true;
    };
  }, [backendConnected, selectedExperimentId]);

  const scaleInvalid = !Number.isFinite(scaleMinK) || !Number.isFinite(scaleMaxK) || scaleMinK >= scaleMaxK;

  // Debounced fetch when slider or experiment changes
  useEffect(() => {
    if (!backendConnected || !selectedExperimentId) return;
    if (debounceRef.current) window.clearTimeout(debounceRef.current);
    debounceRef.current = window.setTimeout(() => {
      void fetchPrediction(timeSec, selectedExperimentId);
    }, playing ? 0 : 120);
    return () => {
      if (debounceRef.current) window.clearTimeout(debounceRef.current);
    };
  }, [timeSec, selectedExperimentId, backendConnected, playing, fetchPrediction]);

  useEffect(() => {
    if (!playing || !backendConnected) return;
    const timer = window.setInterval(() => {
      setTimeSec((prev) => {
        const next = Number((prev + timeStep * speed).toFixed(2));
        return next > maxTimeSec ? 0 : next;
      });
    }, 350);
    return () => window.clearInterval(timer);
  }, [playing, speed, timeStep, maxTimeSec, backendConnected]);

  const liveField: LiveThermalField | null =
    backendConnected && gridData
      ? {
          experimentId: gridData.experiment_id,
          xCoords: gridData.x_coords,
          yCoords: gridData.y_coords,
          temperatureK: gridData.temperature_k,
        }
      : null;

  return (
    <PageContainer
      title="Digital Twin Studio"
      subtitle="Interactive 3D turbine blade thermal field driven by live FastAPI PINN predictions."
    >
      {backendError && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#E7C896] bg-[#FDF3E3] px-4 py-3 text-xs text-[#7A4B12]">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{backendError}</span>
          </div>
          <button
            type="button"
            onClick={() => void connectBackend()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#E7C896] bg-aero-surface px-3 py-1 font-medium text-[#7A4B12] hover:bg-aero-bg"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Retry Connection
          </button>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: 3D Viewport + Playback */}
        <div className="space-y-4 lg:col-span-8">
          <TurbineViewer
            timeSec={timeSec}
            maxTimeSec={maxTimeSec}
            tMinK={scaleMinK}
            tMaxK={scaleMaxK}
            showGrid={showGrid}
            wireframe={wireframe}
            liveField={liveField}
            heightClass="h-[460px]"
          />

          {/* Simulation Control Bar */}
          <div className="rounded-xl border border-aero-border bg-aero-surface p-4 shadow-card">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={!backendConnected}
                  onClick={() => setPlaying((p) => !p)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-aero-primary px-3 py-1.5 text-xs font-medium text-aero-surface hover:bg-aero-forest disabled:opacity-50"
                >
                  {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {playing ? 'Pause' : 'Start'}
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

              <div className="flex items-center gap-2">
                <label htmlFor="step-select" className="text-[11px] text-aero-muted">
                  Step:
                </label>
                <select
                  id="step-select"
                  value={timeStep}
                  onChange={(e) => setTimeStep(Number(e.target.value))}
                  className="rounded-md border border-aero-border bg-aero-bg px-2 py-1 font-mono text-xs"
                >
                  <option value={0.25}>0.25s</option>
                  <option value={0.5}>0.50s</option>
                  <option value={1.0}>1.00s</option>
                </select>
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
                step={timeStep}
                value={timeSec}
                onChange={(e) => setTimeSec(Number(e.target.value))}
                aria-label="Simulation time slider"
                className="h-2 flex-1 cursor-pointer accent-aero-primary"
              />
              <span className="font-mono text-xs font-medium text-aero-text tabular-nums">
                {timeSec.toFixed(2)}s / {maxTimeSec}s
              </span>
            </div>
          </div>
        </div>

        {/* Right: Legend, Model Status & Controls */}
        <div className="space-y-4 lg:col-span-4">
          <TemperatureLegend tMinK={scaleMinK} tMaxK={scaleMaxK} />

          <div className="rounded-xl border border-aero-border bg-aero-surface p-5 shadow-card space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-aero-text">PINN Inference Status</h2>
              <StatusBadge
                label={backendConnected ? (predicting ? 'Predicting' : 'Live PINN') : 'Offline'}
                tone={backendConnected ? (predicting ? 'running' : 'nominal') : 'warning'}
                dot
              />
            </div>

            {experiments.length > 0 && (
              <div>
                <label htmlFor="exp-select" className="block text-xs font-medium text-aero-text">
                  Active Trained Experiment
                </label>
                <select
                  id="exp-select"
                  value={selectedExperimentId}
                  onChange={(e) => setSelectedExperimentId(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-3 py-2 font-mono text-xs text-aero-text"
                >
                  {experiments.map((exp) => (
                    <option key={exp.experiment_id} value={exp.experiment_id}>
                      {exp.experiment_id}
                    </option>
                  ))}
                </select>
              </div>
            )}

            <div className="grid grid-cols-2 gap-3 text-xs">
              <div>
                <label htmlFor="scale-min" className="block text-aero-muted">
                  Scale Min (K)
                </label>
                <input
                  id="scale-min"
                  type="number"
                  value={scaleMinK}
                  onChange={(e) => setScaleMinK(Number(e.target.value) || 600)}
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
              <div>
                <label htmlFor="scale-max" className="block text-aero-muted">
                  Scale Max (K)
                </label>
                <input
                  id="scale-max"
                  type="number"
                  value={scaleMaxK}
                  onChange={(e) => setScaleMaxK(Number(e.target.value) || 900)}
                  className="mt-1 w-full rounded-lg border border-aero-border bg-aero-bg px-2.5 py-1.5 font-mono text-xs"
                />
              </div>
              {scaleInvalid && (
                <p className="col-span-2 text-[11px] font-medium text-[#8B2626]">
                  Scale Min must be strictly less than Scale Max for accurate thermal color mapping.
                </p>
              )}
            </div>

            <div className="flex items-center justify-between border-t border-aero-border pt-3 text-xs">
              <span className="font-medium text-aero-text">Reference Grid</span>
              <button
                type="button"
                onClick={() => setShowGrid((g) => !g)}
                className={`rounded-md px-2.5 py-1 font-medium ${
                  showGrid ? 'bg-aero-soft text-aero-forest' : 'bg-aero-sidebar text-aero-muted'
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
                  wireframe ? 'bg-aero-soft text-aero-forest' : 'bg-aero-sidebar text-aero-muted'
                }`}
              >
                {wireframe ? 'Enabled' : 'Solid'}
              </button>
            </div>

            <div className="space-y-2 border-t border-aero-border pt-3 text-xs">
              <div className="flex justify-between">
                <span className="text-aero-muted">Predicted Tₘᵢₙ</span>
                <span className="font-mono font-semibold text-aero-text tabular-nums">
                  {gridData ? formatTemp(gridData.t_min_k, temperatureUnit) : '—'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-aero-muted">Predicted Tₘₐₓ</span>
                <span className="font-mono font-semibold text-aero-forest tabular-nums">
                  {gridData ? formatTemp(gridData.t_max_k, temperatureUnit) : '—'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-aero-muted">Predicted Tₘₑₐₙ</span>
                <span className="font-mono text-aero-text tabular-nums">
                  {gridData ? formatTemp(gridData.t_mean_k, temperatureUnit) : '—'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-aero-muted">Backend Latency</span>
                <span className="font-mono text-aero-text tabular-nums">
                  {gridData ? `${gridData.inference_ms.toFixed(2)} ms` : '—'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-aero-muted">Geometry Profile</span>
                <span className="truncate font-mono text-aero-text max-w-[160px]" title={geometryMeta?.name ?? 'procedural_demo'}>
                  {geometryMeta ? geometryMeta.name : 'procedural_demo'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-aero-muted">Data Provenance</span>
                <StatusBadge
                  label={geometryMeta?.source_label === 'real_experimental' ? 'Real Experimental' : 'Synthetic / Benchmark'}
                  tone={geometryMeta?.source_label === 'real_experimental' ? 'nominal' : 'demo'}
                />
              </div>
            </div>
          </div>
        </div>
      </div>
    </PageContainer>
  );
};
