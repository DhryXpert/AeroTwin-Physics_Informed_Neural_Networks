import { useEffect, useMemo } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";

function BladeMesh({ mesh, wireframe }) {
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
        side={THREE.DoubleSide}
      />
    </mesh>
  );
}

export default function BladeScene({ mesh, wireframe, isDark }) {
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
        {mesh && <BladeMesh mesh={mesh} wireframe={wireframe} />}
        <OrbitControls makeDefault />
      </Canvas>
    </div>
  );
}
