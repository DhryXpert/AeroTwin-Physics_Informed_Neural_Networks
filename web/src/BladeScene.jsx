import { useEffect, useMemo } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";

function BladeMesh({ mesh, wireframe, translucent }) {
  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(mesh.vertices, 3));
    geo.setIndex(mesh.indices);
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
    return geo;
  }, [mesh]);

  useEffect(() => () => geometry.dispose(), [geometry]);

  return (
    <mesh geometry={geometry} rotation={[-Math.PI / 2, 0, 0]}>
      <meshStandardMaterial
        color="#875cf5"
        metalness={0.35}
        roughness={0.42}
        wireframe={wireframe}
        transparent={translucent && !wireframe}
        opacity={translucent && !wireframe ? 0.35 : 1.0}
        depthWrite={!translucent || wireframe}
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
  wireframe,
  showCollocation,
  isDark,
}) {
  return (
    <div
      className="w-full h-[500px] rounded-xl overflow-hidden border"
      style={{
        backgroundColor: isDark ? "#12121a" : "#f8fafc",
        borderColor: isDark ? "rgba(75, 75, 100, 0.4)" : "#e5e7eb",
      }}
    >
      <Canvas camera={{ position: [90, 50, 95], fov: 42 }}>
        <ambientLight intensity={0.75} />
        <directionalLight position={[70, 90, 70]} intensity={1.35} />
        <directionalLight position={[-70, -40, -70]} intensity={0.45} />
        <gridHelper
          args={[140, 14, "#875cf5", isDark ? "#2e2e40" : "#cbd5e1"]}
          position={[0, -42, 0]}
        />
        {mesh && (
          <BladeMesh
            mesh={mesh}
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
