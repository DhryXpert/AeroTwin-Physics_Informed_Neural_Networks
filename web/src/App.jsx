import { useEffect, useState } from "react";
import { LuBox, LuMoon, LuSun } from "react-icons/lu";
import BladeScene from "./BladeScene";

export default function App() {
  const [theme, setTheme] = useState(() => localStorage.getItem("theme") || "light");
  const [mesh, setMesh] = useState(null);
  const [collocation, setCollocation] = useState(null);
  const [wireframe, setWireframe] = useState(false);
  const [showCollocation, setShowCollocation] = useState(true);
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
    ])
      .then(([meshData, collocData]) => {
        setMesh(meshData);
        setCollocation(collocData);
      })
      .catch((err) => setError(err.message));
  }, []);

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

          {showCollocation && collocation && (
            <div className="flex flex-wrap items-center gap-4 text-xs opacity-80 mb-3">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-sky-400 inline-block" />
                Interior PDE Points ({collocation.num_interior.toLocaleString()})
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-amber-500 inline-block" />
                Boundary BC Points ({collocation.num_boundary.toLocaleString()})
              </span>
            </div>
          )}

          {error ? (
            <div className="p-4 rounded-xl bg-red-500/10 text-red-500 text-sm">
              Failed to load /blade_mesh.json: {error}
            </div>
          ) : (
            <BladeScene
              mesh={mesh}
              collocation={collocation}
              wireframe={wireframe}
              showCollocation={showCollocation}
              isDark={isDark}
            />
          )}
        </section>
      </main>
    </div>
  );
}
