import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import {
  MESH_TEAMS,
  configureTeamMesh,
  setTeamOpacity,
  disposeMesh,
} from "./liveTeamMeshes.js";

const loaded = new Map();
for (const team of MESH_TEAMS) {
  test(`${team}: exported artwork is finite, centered, and renderable`, async () => {
    const bytes = await readFile(
      new URL(`../public/meshes/${team}.glb`, import.meta.url),
    );
    const data = bytes.buffer.slice(
      bytes.byteOffset,
      bytes.byteOffset + bytes.byteLength,
    );
    const { scene } = await new GLTFLoader().parseAsync(data, "");
    configureTeamMesh(scene);
    scene.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(scene);
    assert.ok(box.getCenter(new THREE.Vector3()).length() < 0.01);
    assert.ok(box.getSize(new THREE.Vector3()).length() > 1);
    assert.ok(box.getSize(new THREE.Vector3()).length() < 3.5);
    let meshes = 0;
    const materials = new Map();
    scene.traverse((part) => {
      if (!part.isMesh) return;
      meshes++;
      assert.ok(part.geometry.index.count > 0);
      assert.ok(
        part.geometry.getAttribute("position").array.every(Number.isFinite),
      );
      assert.ok(
        part.geometry.getAttribute("normal").array.every(Number.isFinite),
      );
      assert.equal(part.material.anisotropy, 0);
      const shader = {
        uniforms: {},
        fragmentShader: THREE.ShaderLib.standard.fragmentShader,
      };
      part.material.onBeforeCompile(shader);
      assert.equal(shader.uniforms.uTeamLight, scene.userData.lightUniform);
      assert.ok(shader.fragmentShader.includes("outgoingLight *= uTeamLight;"));
      materials.set(part.material.name, part.material);
    });
    assert.ok(meshes >= 2 && meshes <= 12);
    // Fading must not remove metal interiors from the glass refraction pass
    // once the reveal ends. Each team shares one fade value across its parts.
    setTeamOpacity(scene, 0.4);
    assert.equal(scene.userData.opacityUniform.value, 0.4);
    for (const material of materials.values()) {
      assert.equal(material.transparent, true);
      assert.equal(material.depthWrite, false);
    }
    setTeamOpacity(scene, 1);
    for (const material of materials.values()) {
      assert.equal(material.transparent, false);
      assert.equal(material.depthWrite, true);
    }
    loaded.set(team, materials);
    disposeMesh(scene);
  });
}

test("exports preserve illuminated details and distinct glass finishes", () => {
  for (const [team, name] of [
    ["T01", "Live_Score0"],
    ["T04", "Live_GlowLilac"],
    ["T09", "Live_GlowSand"],
    ["T06", "Live_WindowLight"],
  ]) {
    const material = loaded.get(team).get(name);
    assert.ok(material.emissiveIntensity > 0);
    assert.ok(material.emissive.getHex() > 0);
    assert.equal(material.transmission ?? 0, 0);
  }
  const clear = loaded.get("T06").get("Live_Glass");
  const frosted = loaded.get("T10").get("Live_FrostedGlass");
  const smoke = loaded.get("T07").get("Live_SmokedGlass");
  assert.ok(clear.transmission > 0.9);
  assert.ok(frosted.roughness > clear.roughness);
  assert.ok(smoke.attenuationDistance < clear.attenuationDistance);
});

test("disposing shared geometry and materials releases each resource once", () => {
  const root = new THREE.Group();
  const geometry = new THREE.BoxGeometry();
  const material = new THREE.MeshStandardMaterial();
  let geometries = 0,
    materials = 0;
  geometry.addEventListener("dispose", () => geometries++);
  material.addEventListener("dispose", () => materials++);
  root.add(
    new THREE.Mesh(geometry, material),
    new THREE.Mesh(geometry, [material, material]),
  );
  disposeMesh(root);
  assert.equal(geometries, 1);
  assert.equal(materials, 1);
});
