import React, { useMemo } from 'react';
import { Canvas } from '@react-three/fiber';
import { Grid, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { temperatureToRgb } from '../../utils/units';
import { StatusBadge } from '../ui/StatusBadge';

interface BladeMeshProps {
  timeSec: number;
  maxTimeSec: number;
  tMinK: number;
  tMaxK: number;
  wireframe?: boolean;
  hotspotScale?: number;
}

/**
 * Procedural demonstration turbine blade geometry (cambered airfoil profile extruded
 * along span with twist and thermal field vertex coloring).
 * Modularly replaceable by a GLB/STL CAD loader + PINN field sampler in M5.
 */
const ProceduralTurbineBlade: React.FC<BladeMeshProps> = ({
  timeSec,
  maxTimeSec,
  tMinK,
  tMaxK,
  wireframe = false,
  hotspotScale = 1.0,
}) => {
  const geometry = useMemo(() => {
    // Build a cambered turbine airfoil 2D shape
    const shape = new THREE.Shape();
    const chord = 2.4;
    const steps = 32;

    const upperPts: THREE.Vector2[] = [];
    const lowerPts: THREE.Vector2[] = [];

    for (let i = 0; i <= steps; i++) {
      const s = i / steps; // 0 (leading edge) -> 1 (trailing edge)
      const x = (s - 0.45) * chord;
      const camber = 0.28 * Math.sin(Math.PI * s);
      const halfThick =
        0.34 *
        (0.2969 * Math.sqrt(s) -
          0.126 * s -
          0.3516 * s * s +
          0.2843 * s * s * s -
          0.1015 * s * s * s * s);
      upperPts.push(new THREE.Vector2(x, camber + halfThick));
      lowerPts.push(new THREE.Vector2(x, camber - halfThick * 0.75));
    }

    shape.moveTo(upperPts[0].x, upperPts[0].y);
    for (let i = 1; i < upperPts.length; i++) {
      shape.lineTo(upperPts[i].x, upperPts[i].y);
    }
    for (let i = lowerPts.length - 1; i >= 0; i--) {
      shape.lineTo(lowerPts[i].x, lowerPts[i].y);
    }
    shape.closePath();

    const extrudeGeo = new THREE.ExtrudeGeometry(shape, {
      depth: 3.4,
      steps: 28,
      bevelEnabled: true,
      bevelThickness: 0.04,
      bevelSize: 0.03,
      bevelSegments: 2,
    });

    // Center along Z and apply realistic spanwise blade twist & taper
    extrudeGeo.translate(0, 0, -1.7);
    const pos = extrudeGeo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      const spanFrac = (z + 1.7) / 3.4; // 0 (root) -> 1 (tip)
      const twistAngle = spanFrac * 0.42;
      const taper = 1.0 - spanFrac * 0.18;

      const rx = (x * Math.cos(twistAngle) - y * Math.sin(twistAngle)) * taper;
      const ry = (x * Math.sin(twistAngle) + y * Math.cos(twistAngle)) * taper;
      pos.setXYZ(i, rx, z, ry); // Orient blade upright along Y axis
    }
    extrudeGeo.computeVertexNormals();
    return extrudeGeo;
  }, []);

  // Recompute vertex colors dynamically when timeSec or bounds change
  const coloredGeometry = useMemo(() => {
    const geo = geometry.clone();
    const pos = geo.attributes.position;
    const colors = new Float32Array(pos.count * 3);
    const timeFrac = maxTimeSec > 0 ? Math.min(1, Math.max(0.05, timeSec / maxTimeSec)) : 1;

    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i); // span (-1.7 .. +1.7)
      const z = pos.getZ(i);

      // Leading edge (x < 0) heats faster; mid-chord cooling channel stays cooler; tip is hotter than root
      const leNorm = Math.max(0, Math.min(1, (-x + 1.1) / 2.2));
      const spanNorm = Math.max(0, Math.min(1, (y + 1.7) / 3.4));
      const coolingDist = Math.hypot(x - 0.15, z - 0.05);
      const coolingDip = Math.exp(-coolingDist * coolingDist * 3.8) * 0.35;

      const rawNorm =
        (0.58 * leNorm + 0.28 * spanNorm + 0.18 - coolingDip) *
        (0.25 + 0.75 * Math.sqrt(timeFrac)) *
        hotspotScale;

      const [r, g, b] = temperatureToRgb(rawNorm);
      colors[i * 3] = r;
      colors[i * 3 + 1] = g;
      colors[i * 3 + 2] = b;
    }

    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    return geo;
  }, [geometry, timeSec, maxTimeSec, hotspotScale, tMinK, tMaxK]);

  return (
    <group position={[0, 0.2, 0]}>
      {/* Turbine Root Platform */}
      <mesh position={[0, -1.85, 0]} receiveShadow>
        <boxGeometry args={[2.8, 0.25, 1.3]} />
        <meshStandardMaterial color="#202C25" roughness={0.65} metalness={0.35} />
      </mesh>

      {/* Procedural Blade Mesh */}
      <mesh geometry={coloredGeometry} castShadow receiveShadow>
        <meshStandardMaterial
          vertexColors
          wireframe={wireframe}
          roughness={0.42}
          metalness={0.22}
        />
      </mesh>
    </group>
  );
};

interface TurbineViewerProps {
  timeSec: number;
  maxTimeSec: number;
  tMinK: number;
  tMaxK: number;
  showGrid?: boolean;
  wireframe?: boolean;
  hotspotScale?: number;
  heightClass?: string;
}

export const TurbineViewer: React.FC<TurbineViewerProps> = ({
  timeSec,
  maxTimeSec,
  tMinK,
  tMaxK,
  showGrid = true,
  wireframe = false,
  hotspotScale = 1.0,
  heightClass = 'h-[420px]',
}) => {
  return (
    <div
      className={`relative w-full overflow-hidden rounded-xl border border-aero-border bg-aero-sidebar ${heightClass}`}
    >
      {/* Overlay Labels */}
      <div className="pointer-events-none absolute left-3 top-3 z-10 flex flex-wrap items-center gap-2">
        <StatusBadge label="DEMO · Procedural Blade Geometry" tone="demo" />
        <span className="rounded-full border border-aero-border bg-aero-surface/90 px-2.5 py-0.5 font-mono text-[11px] font-medium text-aero-text tabular-nums">
          t = {timeSec.toFixed(1)}s / {maxTimeSec.toFixed(1)}s
        </span>
      </div>

      <div className="pointer-events-none absolute bottom-3 left-3 z-10 rounded-lg border border-aero-border bg-aero-surface/90 px-2.5 py-1 text-[11px] text-aero-muted">
        Drag to orbit · Scroll to zoom · Right-drag to pan
      </div>

      <Canvas camera={{ position: [3.6, 1.6, 3.8], fov: 42 }} shadows>
        <color attach="background" args={['#EFEEE4']} />
        <ambientLight intensity={0.75} />
        <directionalLight position={[5, 8, 5]} intensity={1.1} castShadow />
        <directionalLight position={[-4, 2, -4]} intensity={0.35} />

        <ProceduralTurbineBlade
          timeSec={timeSec}
          maxTimeSec={maxTimeSec}
          tMinK={tMinK}
          tMaxK={tMaxK}
          wireframe={wireframe}
          hotspotScale={hotspotScale}
        />

        {showGrid && (
          <Grid
            position={[0, -1.98, 0]}
            args={[10, 10]}
            cellSize={0.5}
            cellThickness={0.6}
            cellColor="#A8BCA5"
            sectionSize={2}
            sectionThickness={1}
            sectionColor="#788379"
            fadeDistance={16}
            infiniteGrid
          />
        )}

        <OrbitControls
          enableDamping
          dampingFactor={0.07}
          minDistance={2.2}
          maxDistance={9.5}
        />
      </Canvas>
    </div>
  );
};
