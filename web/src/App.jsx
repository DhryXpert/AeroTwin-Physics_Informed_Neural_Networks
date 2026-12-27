import { useEffect, useMemo, useRef, useState } from "react";
import { LuBox, LuFlame, LuMoon, LuPause, LuPlay, LuRotateCcw, LuSun } from "react-icons/lu";
import { interpolateTurbo } from "d3-scale-chromatic";
import BladeScene from "./BladeScene";

function getTimeline(heatmap) {
  if (!heatmap?.snapshots) return [];
  const rawTimes =
    Array.isArray(heatmap.times_s) && heatmap.times_s.length > 0
      ? heatmap.times_s
      : Object.keys(heatmap.snapshots).map((k) => parseFloat(k));

  return rawTimes
    .map((t) => ({ t: Number(t), key: `${Number(t)}s` }))
    .filter((entry) => Array.isArray(heatmap.snapshots[entry.key]))
    .sort((a, b) => a.t - b.t);
}

function interpolateTemps(heatmap, timeline, timeSec) {
  if (!heatmap?.snapshots || timeline.length === 0) return null;
  if (timeSec <= timeline[0].t) return heatmap.snapshots[timeline[0].key];
  const last = timeline[timeline.length - 1];
  if (timeSec >= last.t) return heatmap.snapshots[last.key];

  let idx = 0;
  while (idx < timeline.length - 2 && timeline[idx + 1].t < timeSec) {
    idx += 1;
  }
  const f0 = timeline[idx];
  const f1 = timeline[idx + 1];
  const a0 = heatmap.snapshots[f0.key];
  const a1 = heatmap.snapshots[f1.key];
  const span = Math.max(f1.t - f0.t, 1e-6);
  const alpha = (timeSec - f0.t) / span;

  const blended = new Float32Array(a0.length);
  for (let i = 0; i < a0.length; i++) {
    blended[i] = a0[i] + (a1[i] - a0[i]) * alpha;
  }
  return blended;
}

function ColorbarLegend({ tMin, tMax, source }) {
  const gradient = useMemo(() => {
    const stops = [0, 0.25, 0.5, 0.75, 1].map(
      (t) => `${interpolateTurbo(t)} ${Math.round(t * 100)}%`
    );
    return `linear-gradient(to right, ${stops.join(", ")})`;
  }, []);

  const tMid = ((tMin + tMax) / 2).toFixed(0);

  return (
    <div className="pt-3 mt-3 border-t border-gray-200/40 shrink-0">
      <div className="flex justify-between text-xs font-medium mb-1">
        <span>Temperature Gradient (K)</span>
        <span className="opacity-65">{source}</span>
      </div>
      <div
        className="h-2.5 w-full rounded-full border border-black/10"
        style={{ background: gradient }}
      />
      <div className="flex justify-between text-[11px] opacity-75 mt-1 font-mono">
        <span>{tMin.toFixed(0)} K (Root)</span>
        <span>{tMid} K</span>
        <span>{tMax.toFixed(0)} K (Hot Gas LE)</span>
      </div>
    </div>
  );
}

export default function App() {
  const [theme, setTheme] = useState(() => localStorage.getItem("theme") || "light");
  const [mesh, setMesh] = useState(null);
  const [collocation, setCollocation] = useState(null);
  const [heatmap, setHeatmap] = useState(null);
  const [timeSec, setTimeSec] = useState(10);
  const [isPlaying, setIsPlaying] = useState(false);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showCollocation, setShowCollocation] = useState(false);
  const [wireframe, setWireframe] = useState(false);
  const [error, setError] = useState(null);
  const lastFrameRef = useRef(null);

  const isDark = theme === "dark";
  const timeline = useMemo(() => getTimeline(heatmap), [heatmap]);
  const maxTime = timeline.length > 0 ? timeline[timeline.length - 1].t : 10;

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("theme", theme);
  }, [theme]);

  useEffect(() => {
    Promise.all([
      fetch("/blade_mesh.json").then((res) => {
        if (!res.ok) throw new Error(`blade_mesh.json: HTTP ${res.status}`);
        return res.json();
      }),
      fetch("/collocation_points.json")
        .then((res) => (res.ok ? res.json() : null))
        .catch(() => null),
      fetch("/blade_heatmap.json")
        .then((res) => (res.ok ? res.json() : null))
        .catch(() => null),
    ])
      .then(([meshData, collocData, heatmapData]) => {
        setMesh(meshData);
        setCollocation(collocData);
        setHeatmap(heatmapData);
        if (heatmapData?.default_snapshot) {
          const parsed = parseFloat(heatmapData.default_snapshot);
          if (!Number.isNaN(parsed)) setTimeSec(parsed);
        }
        if (!heatmapData && collocData) {
          setShowCollocation(true);
        }
      })
      .catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    if (!isPlaying || !showHeatmap || timeline.length < 2) {
      lastFrameRef.current = null;
      return undefined;
    }

    let rafId = 0;
    const tick = (now) => {
      if (lastFrameRef.current !== null) {
        const dt = (now - lastFrameRef.current) / 1000;
        setTimeSec((prev) => {
          const next = prev + dt * 1.5;
          return next > maxTime ? 0 : next;
        });
      }
      lastFrameRef.current = now;
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, showHeatmap, timeline.length, maxTime]);

  const currentTemps = useMemo(
    () => interpolateTemps(heatmap, timeline, timeSec),
    [heatmap, timeline, timeSec]
  );

  const togglePlay = () => {
    if (!isPlaying && timeSec >= maxTime - 0.05) {
      setTimeSec(0);
    }
    setIsPlaying((p) => !p);
  };

  const quickTimes = useMemo(() => {
    const candidates = [0, 1, 5, 10];
    return candidates.filter((t) => t <= maxTime + 1e-6);
  }, [maxTime]);

  return (
    <div className="min-h-screen lg:h-screen flex flex-col lg:overflow-hidden">
      <header
        className="flex items-center justify-between py-3 px-6 border-b shrink-0 z-20"
        style={{
          backgroundColor: isDark ? "#1a1a24" : "#ffffff",
          borderColor: isDark ? "#252538" : "rgba(229, 231, 235, 0.7)",
        }}
      >
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-full bg-primary text-white flex items-center justify-center">
            <LuBox size={18} />
          </div>
          <div>
            <h1 className="text-base font-semibold leading-tight">AeroTwin</h1>
            <p className="text-[11px] opacity-60">PINN Turbine Blade Thermal Twin</p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setTheme(isDark ? "light" : "dark")}
          aria-label="Toggle Theme"
          className="theme-toggle-btn"
        >
          {isDark ? <LuSun size={18} /> : <LuMoon size={18} />}
        </button>
      </header>

      <main className="flex-1 min-h-0 max-w-[1440px] w-full mx-auto p-4 lg:p-5">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 h-full">
          {/* Left Column: 3D Viewport */}
          <section className="card lg:col-span-8 flex flex-col min-h-0">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3 shrink-0">
              <div>
                <h2 className="text-sm font-semibold">
                  {mesh ? mesh.name : "3D Turbine Blade Mesh"}
                </h2>
                <p className="text-[11px] opacity-65">
                  {mesh
                    ? `${mesh.num_vertices.toLocaleString()} vertices • ${mesh.num_faces.toLocaleString()} triangles • Drag to orbit, scroll to zoom`
                    : "Loading blade mesh..."}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {heatmap && (
                  <button
                    type="button"
                    aria-pressed={showHeatmap}
                    onClick={() => setShowHeatmap((s) => !s)}
                    className="card-btn"
                    style={
                      showHeatmap
                        ? {
                            backgroundColor: "#875cf5",
                            color: "#ffffff",
                            borderColor: "#875cf5",
                          }
                        : undefined
                    }
                  >
                    <LuFlame size={14} />
                    {showHeatmap ? "Heatmap On" : "Heatmap Off"}
                  </button>
                )}

                {collocation && (
                  <button
                    type="button"
                    aria-pressed={showCollocation}
                    onClick={() => setShowCollocation((s) => !s)}
                    className="card-btn"
                    style={
                      showCollocation
                        ? {
                            backgroundColor: "#875cf5",
                            color: "#ffffff",
                            borderColor: "#875cf5",
                          }
                        : undefined
                    }
                  >
                    {showCollocation ? "Hide Collocation" : "Show Collocation"}
                  </button>
                )}

                <button
                  type="button"
                  aria-pressed={wireframe}
                  onClick={() => setWireframe((w) => !w)}
                  className="card-btn"
                >
                  {wireframe ? "Solid View" : "Wireframe View"}
                </button>
              </div>
            </div>

            {error ? (
              <div className="p-4 rounded-xl bg-red-500/10 text-red-500 text-sm">
                Failed to load /blade_mesh.json: {error}
              </div>
            ) : (
              <BladeScene
                mesh={mesh}
                collocation={collocation}
                heatmap={heatmap}
                temps={currentTemps}
                showHeatmap={showHeatmap}
                showCollocation={showCollocation}
                wireframe={wireframe}
                isDark={isDark}
              />
            )}

            {showHeatmap && heatmap && (
              <ColorbarLegend
                tMin={heatmap.t_min_k}
                tMax={heatmap.t_max_k}
                source={heatmap.source}
              />
            )}
          </section>

          {/* Right Column: Parallel Controls, Physics Audit & Blade Specs */}
          <aside className="lg:col-span-4 flex flex-col gap-4 min-h-0 lg:overflow-y-auto">
            <section className="card">
              <h3 className="text-sm font-semibold mb-3">Simulation Controls</h3>

              {showHeatmap && timeline.length > 0 && (
                <div className="mb-3 space-y-2.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="opacity-70">Transient Playback (0–{maxTime}s)</span>
                    <span className="font-mono font-semibold text-primary">
                      t = {timeSec.toFixed(1)} s
                    </span>
                  </div>

                  <input
                    type="range"
                    min={0}
                    max={maxTime}
                    step={0.1}
                    value={timeSec}
                    aria-label="Thermal simulation time in seconds"
                    onChange={(e) => {
                      setIsPlaying(false);
                      setTimeSec(parseFloat(e.target.value));
                    }}
                    className="w-full accent-[#875cf5] cursor-pointer"
                  />

                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={togglePlay}
                      aria-pressed={isPlaying}
                      className="flex-1 flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg text-xs font-medium cursor-pointer transition-colors bg-primary text-white hover:opacity-95"
                    >
                      {isPlaying ? <LuPause size={14} /> : <LuPlay size={14} />}
                      {isPlaying ? "Pause" : "Play 0–10s"}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setIsPlaying(false);
                        setTimeSec(0);
                      }}
                      aria-label="Reset time to 0s"
                      className="card-btn"
                    >
                      <LuRotateCcw size={14} />
                      Reset
                    </button>
                  </div>

                  <div className="grid grid-cols-4 gap-1.5 text-[11px]">
                    {quickTimes.map((t) => {
                      const active = Math.abs(timeSec - t) < 0.06;
                      return (
                        <button
                          key={t}
                          type="button"
                          onClick={() => {
                            setIsPlaying(false);
                            setTimeSec(t);
                          }}
                          className="py-1.5 rounded-lg border cursor-pointer font-mono font-medium transition-colors"
                          style={
                            active
                              ? {
                                  backgroundColor: "#875cf5",
                                  color: "#ffffff",
                                  borderColor: "#875cf5",
                                }
                              : {
                                  borderColor: isDark ? "#3a3a50" : "#e2e8f0",
                                }
                          }
                        >
                          {t}s
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {collocation && (
                <div className="pt-2 border-t border-gray-200/40 text-xs space-y-1.5">
                  <div className="opacity-70 font-medium">Collocation Point Cloud</div>
                  <div className="flex items-center justify-between">
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-full bg-sky-400 inline-block" />
                      Interior PDE
                    </span>
                    <span className="font-mono">
                      {collocation.num_interior.toLocaleString()}
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-full bg-amber-500 inline-block" />
                      Boundary BC
                    </span>
                    <span className="font-mono">
                      {collocation.num_boundary.toLocaleString()}
                    </span>
                  </div>
                </div>
              )}
            </section>

            {heatmap?.audit && (
              <section className="card">
                <h3 className="text-sm font-semibold mb-3">Physics Audit</h3>
                <div className="grid grid-cols-2 gap-2.5 text-xs">
                  <div className="metric-tile">
                    <div className="opacity-65">Unseen Points</div>
                    <div className="text-sm font-semibold mt-0.5 font-mono">
                      {heatmap.audit.n_unseen_points.toLocaleString()}
                    </div>
                  </div>
                  <div className="metric-tile">
                    <div className="opacity-65">Norm. PDE Residual</div>
                    <div className="text-sm font-semibold mt-0.5 font-mono text-emerald-500">
                      {heatmap.audit.normalized_residual_pct}%
                    </div>
                  </div>
                  <div className="metric-tile">
                    <div className="opacity-65">Rel L2 vs. 3D FD</div>
                    <div className="text-sm font-semibold mt-0.5 font-mono">
                      {heatmap.audit.rel_l2_vs_fd_pct}%
                    </div>
                  </div>
                  <div className="metric-tile">
                    <div className="opacity-65">RMSE vs. 3D FD</div>
                    <div className="text-sm font-semibold mt-0.5 font-mono">
                      {heatmap.audit.rmse_kelvin_vs_fd} K
                    </div>
                  </div>
                </div>
              </section>
            )}

            <section className="card">
              <h3 className="text-sm font-semibold mb-3">Blade &amp; PDE Specs</h3>
              <div className="space-y-2 text-xs">
                <div className="flex justify-between py-1 border-b border-gray-200/40">
                  <span className="opacity-65">Airfoil</span>
                  <span className="font-mono font-medium">NACA 2412</span>
                </div>
                <div className="flex justify-between py-1 border-b border-gray-200/40">
                  <span className="opacity-65">Span × Root Chord</span>
                  <span className="font-mono font-medium">80 × 40 mm</span>
                </div>
                <div className="flex justify-between py-1 border-b border-gray-200/40">
                  <span className="opacity-65">Twist / Taper</span>
                  <span className="font-mono font-medium">0° → 28° / 0.72</span>
                </div>
                {heatmap && (
                  <div className="flex justify-between py-1">
                    <span className="opacity-65">Thermal Range</span>
                    <span className="font-mono font-medium">
                      {heatmap.t_min_k} K → {heatmap.t_max_k} K
                    </span>
                  </div>
                )}
              </div>
            </section>
          </aside>
        </div>
      </main>
    </div>
  );
}
