import { useEffect, useMemo, useState } from "react";
import { LuBox, LuFlame, LuMoon, LuSun } from "react-icons/lu";
import { interpolateTurbo } from "d3-scale-chromatic";
import BladeScene from "./BladeScene";

function ColorbarLegend({ tMin, tMax, source }) {
  const gradient = useMemo(() => {
    const stops = [0, 0.25, 0.5, 0.75, 1].map(
      (t) => `${interpolateTurbo(t)} ${Math.round(t * 100)}%`
    );
    return `linear-gradient(to right, ${stops.join(", ")})`;
  }, []);

  const tMid = ((tMin + tMax) / 2).toFixed(0);

  return (
    <div className="mt-4 pt-3 border-t border-gray-200/50 flex flex-wrap items-center justify-between gap-4">
      <div className="flex-1 min-w-[240px]">
        <div className="flex justify-between text-xs font-medium mb-1.5">
          <span>Temperature Gradient (K)</span>
          <span className="opacity-65">{source}</span>
        </div>
        <div
          className="h-3 w-full rounded-full border border-black/10"
          style={{ background: gradient }}
        />
        <div className="flex justify-between text-[11px] opacity-75 mt-1 font-mono">
          <span>{tMin.toFixed(0)} K (Root)</span>
          <span>{tMid} K</span>
          <span>{tMax.toFixed(0)} K (Hot Gas LE)</span>
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const [theme, setTheme] = useState(() => localStorage.getItem("theme") || "light");
  const [mesh, setMesh] = useState(null);
  const [collocation, setCollocation] = useState(null);
  const [heatmap, setHeatmap] = useState(null);
  const [snapshot, setSnapshot] = useState("10s");
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showCollocation, setShowCollocation] = useState(false);
  const [wireframe, setWireframe] = useState(false);
  const [error, setError] = useState(null);

  const isDark = theme === "dark";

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
          setSnapshot(heatmapData.default_snapshot);
        }
        if (!heatmapData && collocData) {
          setShowCollocation(true);
        }
      })
      .catch((err) => setError(err.message));
  }, []);

  const snapshotKeys = heatmap ? Object.keys(heatmap.snapshots) : [];

  return (
    <div className="min-h-screen">
      <header
        className="flex items-center justify-between py-4 px-7 border-b sticky top-0 z-20"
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
            <h1 className="text-lg font-semibold leading-tight">AeroTwin</h1>
            <p className="text-xs opacity-60">PINN Turbine Blade Thermal Twin</p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setTheme(isDark ? "light" : "dark")}
          aria-label="Toggle Theme"
          className="theme-toggle-btn"
        >
          {isDark ? <LuSun size={20} /> : <LuMoon size={20} />}
        </button>
      </header>

      <main className="max-w-6xl mx-auto p-6">
        <section className="card">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div>
              <h2 className="text-base font-semibold">
                {mesh ? mesh.name : "3D Turbine Blade Mesh"}
              </h2>
              <p className="text-xs opacity-65">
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

          <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
            {showHeatmap && snapshotKeys.length > 0 && (
              <div className="flex items-center gap-2 text-xs">
                <span className="opacity-70 font-medium">Snapshot:</span>
                {snapshotKeys.map((key) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setSnapshot(key)}
                    className="px-2.5 py-1 rounded-md border cursor-pointer font-mono transition-colors"
                    style={
                      snapshot === key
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
                    t = {key}
                  </button>
                ))}
              </div>
            )}

            {showCollocation && collocation && (
              <div className="flex flex-wrap items-center gap-4 text-xs opacity-80">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full bg-sky-400 inline-block" />
                  Interior PDE ({collocation.num_interior.toLocaleString()})
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full bg-amber-500 inline-block" />
                  Boundary BC ({collocation.num_boundary.toLocaleString()})
                </span>
              </div>
            )}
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
              snapshot={snapshot}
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

          {heatmap?.audit && (
            <div className="mt-3 grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div className="p-2.5 rounded-lg bg-gray-50 border border-gray-200/50">
                <div className="opacity-65">Unseen Audit Points</div>
                <div className="font-semibold mt-0.5">
                  {heatmap.audit.n_unseen_points.toLocaleString()}
                </div>
              </div>
              <div className="p-2.5 rounded-lg bg-gray-50 border border-gray-200/50">
                <div className="opacity-65">Normalized PDE Residual</div>
                <div className="font-semibold mt-0.5">
                  {heatmap.audit.normalized_residual_pct}%
                </div>
              </div>
              <div className="p-2.5 rounded-lg bg-gray-50 border border-gray-200/50">
                <div className="opacity-65">Rel L2 vs. 3D FD</div>
                <div className="font-semibold mt-0.5">
                  {heatmap.audit.rel_l2_vs_fd_pct}%
                </div>
              </div>
              <div className="p-2.5 rounded-lg bg-gray-50 border border-gray-200/50">
                <div className="opacity-65">RMSE vs. 3D FD</div>
                <div className="font-semibold mt-0.5">
                  {heatmap.audit.rmse_kelvin_vs_fd} K
                </div>
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
