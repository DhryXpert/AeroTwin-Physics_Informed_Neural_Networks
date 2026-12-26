import { useEffect, useMemo } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { interpolateTurbo } from "d3-scale-chromatic";
import * as THREE from "three";

function BladeMesh({ mesh, temps, tMin, tMax, showHeatmap, wireframe, translucent }) {
  const hasColors = Boolean(showHeatmap && temps && temps.length === mesh.num_vertices);

  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(mesh.vertices, 3));
    geo.setIndex(mesh.indices);
    geo.computeVertexNormals();
    geo.computeBoundingSphere();

    const colors = new Float32Array(mesh.num_vertices * 3);
    colors.fill(1.0);
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    return geo;
  }, [mesh]);

  useEffect(() => {
    if (!hasColors) return;
    const colorAttr = geometry.getAttribute("color");
    const colors = colorAttr.array;
    const span = Math.max(tMax - tMin, 1e-6);
    const c = new THREE.Color();
    for (let i = 0; i < mesh.num_vertices; i++) {
      const norm = Math.min(1, Math.max(0, (temps[i] - tMin) / span));
      c.set(interpolateTurbo(norm));
      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;
    }
    colorAttr.needsUpdate = true;
  }, [geometry, mesh.num_vertices, temps, tMin, tMax, hasColors]);

  useEffect(() => () => geometry.dispose(), [geometry]);

  return (
    <mesh geometry={geometry} rotation={[-Math.PI / 2, 0, 0]}>
      <meshStandardMaterial
        key={hasColors ? "heatmap" : "solid"}
        color={hasColors ? "#ffffff" : "#875cf5"}
        vertexColors={hasColors}
        metalness={hasColors ? 0.12 : 0.35}
        roughness={hasColors ? 0.55 : 0.42}
        wireframe={wireframe}
        transparent={translucent && !wireframe && !hasColors}
        opacity={translucent && !wireframe && !hasColors ? 0.35 : 1.0}
        depthWrite={!translucent || wireframe || hasColors}
        side={THREE.DoubleSide}
      />
    </mesh>
  );
}

function CollocationPoints({ collocation }) {
  const { interiorGeo, boundaryGeo } = useMemo(() => {
    const intGeo = new THREE.BufferGeometry();
    intGeo.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(collocation.interior, 3)
    );

    const bndGeo = new THREE.BufferGeometry();
    bndGeo.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(collocation.boundary, 3)
    );

    return { interiorGeo: intGeo, boundaryGeo: bndGeo };
  }, [collocation]);

  useEffect(() => {
    return () => {
      interiorGeo.dispose();
      boundaryGeo.dispose();
    };
  }, [interiorGeo, boundaryGeo]);

  return (
    <group rotation={[-Math.PI / 2, 0, 0]}>
      <points geometry={interiorGeo}>
        <pointsMaterial color="#38bdf8" size={1.15} sizeAttenuation />
      </points>
      <points geometry={boundaryGeo}>
        <pointsMaterial color="#f59e0b" size={1.45} sizeAttenuation />
      </points>
    </group>
  );
}

export default function BladeScene({
  mesh,
  collocation,
  heatmap,
  snapshot,
  temps: tempsProp,
  showHeatmap,
  showCollocation,
  wireframe,
  isDark,
}) {
  const temps = tempsProp || heatmap?.snapshots?.[snapshot] || null;

  return (
    <div
      className="w-full h-[360px] lg:h-full lg:flex-1 lg:min-h-0 rounded-xl overflow-hidden border"
      style={{
        backgroundColor: isDark ? "#12121a" : "#f8fafc",
        borderColor: isDark ? "rgba(75, 75, 100, 0.4)" : "#e5e7eb",
      }}
    >
      <Canvas camera={{ position: [90, 50, 95], fov: 42 }}>
        <ambientLight intensity={0.8} />
        <directionalLight position={[70, 90, 70]} intensity={1.25} />
        <directionalLight position={[-70, -40, -70]} intensity={0.45} />
        <gridHelper
          args={[140, 14, "#875cf5", isDark ? "#2e2e40" : "#cbd5e1"]}
          position={[0, -42, 0]}
        />
        {mesh && (
          <BladeMesh
            mesh={mesh}
            temps={temps}
            tMin={heatmap?.t_min_k ?? 300}
            tMax={heatmap?.t_max_k ?? 1100}
            showHeatmap={showHeatmap}
            wireframe={wireframe}
            translucent={showCollocation && Boolean(collocation)}
          />
        )}
        {showCollocation && collocation && (
          <CollocationPoints collocation={collocation} />
        )}
        <OrbitControls makeDefault />
      </Canvas>
    </div>
  );
}
