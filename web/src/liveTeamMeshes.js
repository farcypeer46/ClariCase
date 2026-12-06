import * as THREE from "three";
import { glassFacing, guardTransmissionMips } from "./glassShaders.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

export const MESH_TEAMS = new Set(
  Array.from({ length: 11 }, (_, i) => `T${String(i + 1).padStart(2, "0")}`),
);

// Preserve the character of each original Blender glass instead of making
// the frosted envelope, smoked cap, and clear house share one material.
const GLASS_FINISHES = {
  Live_Glass: {
    roughness: 0.045,
    thickness: 0.38,
    tint: 0xe2dcff,
    distance: 2.5,
    edge: 0.12,
  },
  Live_LilacGlass: {
    roughness: 0.055,
    thickness: 0.22,
    tint: 0xb89aff,
    distance: 1.1,
    edge: 0.18,
  },
  Live_SmokedGlass: {
    roughness: 0.065,
    thickness: 0.2,
    tint: 0x62557e,
    distance: 0.6,
    edge: 0.08,
  },
  Live_FrostedGlass: {
    roughness: 0.2,
    thickness: 0.16,
    tint: 0xd1bdff,
    distance: 1.65,
    edge: 0.1,
  },
};

export function disposeMesh(root) {
  const materials = new Set();
  const geometries = new Set();
  root.traverse((o) => {
    if (o.geometry) geometries.add(o.geometry);
    if (o.material)
      (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) =>
        materials.add(m),
      );
  });
  geometries.forEach((g) => g.dispose());
  materials.forEach((m) => m.dispose());
}

export async function loadTeamMesh(team, base, signal) {
  const response = await fetch(`${base}meshes/${team}.glb`, { signal });
  if (!response.ok) throw new Error("Live artwork unavailable");
  const gltf = await new GLTFLoader().parseAsync(
    await response.arrayBuffer(),
    base,
  );
  if (signal.aborted) {
    disposeMesh(gltf.scene);
    throw new DOMException("Aborted", "AbortError");
  }
  configureTeamMesh(gltf.scene);
  return gltf.scene;
}

export function setTeamOpacity(root, value) {
  const opacity = THREE.MathUtils.clamp(value, 0, 1);
  root.userData.opacityUniform.value = opacity;
  const fading = opacity < 0.999;
  for (const material of root.userData.materials) {
    if (material.transparent !== fading) {
      material.transparent = fading;
      material.depthWrite = !fading;
      material.needsUpdate = true;
    }
  }
}

export function configureTeamMesh(root) {
  const seen = new Set();
  root.userData.materials = seen;
  root.userData.hasGlass = false;
  const light = { value: 1 };
  const opacity = { value: 0 };
  root.userData.opacityUniform = opacity;
  root.userData.lightUniform = light;
  root.traverse((o) => {
    if (!o.isMesh) return;
    // GLB geometry includes all bevels, curves, and raised lettering, so its
    // bounds are reliable and off-screen parts can be culled normally.
    o.frustumCulled = true;
    const materials = Array.isArray(o.material) ? o.material : [o.material];
    for (const m of materials) {
      if (seen.has(m)) continue;
      seen.add(m);
      m.envMapIntensity = 0.8;
      // Procedural Blender parts have no UV/tangent map. Anisotropic BRDFs
      // without that basis produce invalid highlights in Three r160.
      m.anisotropy = 0;
      m.side = THREE.FrontSide;
      m.transparent = true;
      m.forceSinglePass = true;
      m.depthWrite = false;
      const glass = GLASS_FINISHES[m.name];
      if (glass) {
        root.userData.hasGlass = true;
        m.transmission = 0.97;
        m.clearcoat = 0.25;
        m.iridescence = 0.12;
        m.thickness = glass.thickness;
        m.roughness = glass.roughness;
        m.attenuationColor = new THREE.Color(glass.tint);
        m.attenuationDistance = glass.distance;
        m.envMapIntensity = 1.4;
        m.onBeforeCompile = (shader) => {
          shader.fragmentShader = shader.fragmentShader.replace(
            "#include <emissivemap_fragment>",
            `#include <emissivemap_fragment>\nfloat edge = pow(${glassFacing}, 3.); totalEmissiveRadiance += vec3(.3,.24,.5)*edge*${glass.edge.toFixed(2)};`,
          );
        };
        m.customProgramCacheKey = () => `team-glass-edge-${glass.edge}`;
      } else if (m.metalness > 0.5) {
        m.roughness = Math.max(0.15, m.roughness);
      }
      const finish = m.onBeforeCompile;
      m.onBeforeCompile = (shader, renderer) => {
        finish.call(m, shader, renderer);
        guardTransmissionMips(shader);
        shader.uniforms.uTeamOpacity = opacity;
        shader.uniforms.uTeamLight = light;
        shader.fragmentShader =
          `uniform float uTeamLight, uTeamOpacity;\n${shader.fragmentShader}`.replace(
            "#include <opaque_fragment>",
            "outgoingLight *= uTeamLight; diffuseColor.a *= uTeamOpacity;\n#include <opaque_fragment>",
          );
      };
      m.customProgramCacheKey = () =>
        `team-light-fade-safe-mips-v2-${glass?.edge || 0}`;
    }
  });
}
