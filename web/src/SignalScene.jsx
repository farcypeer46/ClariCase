import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { ShaderPass } from "three/examples/jsm/postprocessing/ShaderPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { RGBELoader } from "three/examples/jsm/loaders/RGBELoader.js";
import { planAtlasLabels } from "./sceneLayout.js";
import { sheetBytes, sheetEvictions, sceneViewport } from "./sceneResources.js";
import "./signal-scene.css";
import { DecodeText } from "./ExperienceEffects.jsx";
import {
  JOURNEY_SECONDS,
  smoothJourney,
  atlasActivity,
} from "./experienceMotion.js";
import { glassFacing, guardTransmissionMips } from "./glassShaders.js";
import {
  MESH_TEAMS,
  loadTeamMesh,
  setTeamOpacity,
  disposeMesh,
} from "./liveTeamMeshes.js";

const ASSET_BASE = `${import.meta.env.BASE_URL || "/"}`;

const SHORT_NAMES = [
  "Credit reporting",
  "Debt collection",
  "Credit cards",
  "Bank accounts",
  "Money transfers",
  "Mortgages",
  "Student loans",
  "Vehicle finance",
  "Personal loans",
  "Prepaid cards",
  "Debt management",
];

// A closed, flattened trefoil band. The wide faces catch the environment while
// the rounded edges retain a narrow spectral highlight as the sculpture turns.
function ribbonGeometry(start, end, segments) {
  const vertices = [],
    indices = [];
  const sections = 16;
  const point = (t) =>
    new THREE.Vector3(
      (2 + 0.48 * Math.cos(3 * t)) * Math.cos(2 * t) * 0.52,
      (2 + 0.48 * Math.cos(3 * t)) * Math.sin(2 * t) * 0.52,
      Math.sin(3 * t) * 0.44,
    );
  for (let i = 0; i <= segments; i++) {
    const t = start + ((end - start) * i) / segments;
    const center = point(t);
    const tangent = point(t + 0.001)
      .sub(point(t - 0.001))
      .normalize();
    const normal = new THREE.Vector3(0, 0, 1).cross(tangent).normalize();
    const binormal = tangent.clone().cross(normal).normalize();
    const twist = Math.sin(t * 3) * 0.5 + t;
    const u = normal
      .clone()
      .multiplyScalar(Math.cos(twist))
      .addScaledVector(binormal, Math.sin(twist));
    const v = tangent.clone().cross(u).normalize();
    for (let j = 0; j < sections; j++) {
      const a = (j / sections) * Math.PI * 2;
      const c = Math.cos(a),
        s = Math.sin(a);
      const wide = Math.sign(c) * Math.pow(Math.abs(c), 0.5) * 0.245;
      const thin = Math.sign(s) * Math.pow(Math.abs(s), 0.5) * 0.065;
      const p = center
        .clone()
        .addScaledVector(u, wide)
        .addScaledVector(v, thin);
      vertices.push(p.x, p.y, p.z);
      if (i < segments) {
        const k = i * sections + j,
          n = i * sections + ((j + 1) % sections);
        indices.push(k, k + sections, n, n, k + sections, n + sections);
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(vertices, 3),
  );
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

function glowTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const context = canvas.getContext("2d");
  const gradient = context.createRadialGradient(64, 64, 0, 64, 64, 64);
  gradient.addColorStop(0, "rgba(255,255,255,1)");
  gradient.addColorStop(0.15, "rgba(255,255,255,.8)");
  gradient.addColorStop(0.45, "rgba(255,255,255,.12)");
  gradient.addColorStop(1, "rgba(255,255,255,0)");
  context.fillStyle = gradient;
  context.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(canvas);
}

// The scattered and surface positions are uploaded once. Assembly, wandering,
// and pointer disturbance run on the GPU; drafting is never model confidence.
const particleVertex = `
  attribute vec3 aTarget;
  attribute float aSeed;
  uniform float uTime, uAssembly, uDrift, uPointerStrength, uPixelRatio;
  uniform vec3 uPointer;
  uniform mat4 uTargetMatrix;
  varying float vSeed, vDepth;
  void main() {
    vec3 scattered = position;
    float c = cos(uDrift), s = sin(uDrift);
    scattered.xz = mat2(c, -s, s, c) * scattered.xz;
    scattered.y += sin(uTime * .12 + aSeed * 91.) * .14;
    scattered.x += cos(uTime * .09 + aSeed * 58.) * .09;
    vec3 assembled = (uTargetMatrix * vec4(aTarget, 1.)).xyz;
    vec3 p = mix(scattered, assembled, smoothstep(0., 1., uAssembly));
    vec3 away = p - uPointer;
    float influence = exp(-dot(away, away) * .5) * uPointerStrength;
    p.xy += vec2(-away.y, away.x) * influence * (1. - uAssembly * .85);
    vec4 mv = modelViewMatrix * vec4(p, 1.);
    gl_Position = projectionMatrix * mv;
    gl_PointSize = clamp((1.1 + aSeed * 1.35) * uPixelRatio * (6. / max(2., -mv.z)), 1., 4.5);
    vSeed = aSeed;
    vDepth = clamp((-mv.z - 1.) / 14., 0., 1.);
  }
`;
const particleFragment = `
  uniform float uOpacity, uAssembly;
  varying float vSeed, vDepth;
  void main() {
    vec2 p = gl_PointCoord - .5;
    float d = length(p);
    if (d > .5) discard;
    float alpha = exp(-d * d * 17.) * uOpacity * (1. - vDepth * .8);
    vec3 cool = mix(vec3(.44,.53,.83), vec3(.85,.74,1.), vSeed);
    vec3 color = mix(cool, vec3(1.,.87,.73), step(.94, vSeed) * .55);
    gl_FragColor = vec4(color * (1. + uAssembly * .45), alpha);
  }
`;
const grainShader = {
  uniforms: {
    tDiffuse: { value: null },
    uTime: { value: 0 },
    uAmount: { value: 0.006 },
    uLens: { value: new THREE.Vector2(-2, -2) },
    uSculpture: { value: new THREE.Vector2(0.5, 0.5) },
    uLensAmount: { value: 0 },
    uAspect: { value: 1 },
  },
  vertexShader: `varying vec2 vUv; void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
  fragmentShader: `uniform sampler2D tDiffuse;uniform float uTime,uAmount,uLensAmount,uAspect;uniform vec2 uLens,uSculpture;varying vec2 vUv;
    void main(){
    vec2 aspect=vec2(uAspect,1.);
    vec2 d=(vUv-uLens)*aspect;
    float lens=exp(-dot(d,d)*900.);
    vec2 obj=(vUv-uSculpture)*aspect;
    float mask=1.-smoothstep(.15,.32,length(obj));
    vec2 uv=clamp(vUv+d/aspect*lens*.09*mask*uLensAmount,vec2(0.),vec2(1.));
    vec4 c=texture2D(tDiffuse,uv);float n=fract(sin(dot(vUv*vec2(1920.,1080.)+floor(uTime*12.),vec2(12.9898,78.233)))*43758.5453)-.5;
    gl_FragColor=vec4(clamp(c.rgb+n*uAmount,0.,64.),c.a);}`,
};
// The result is drawn as light through a prism: the story enters the glass as
// one ray and leaves as eleven, one per team. Rays are camera-facing ribbons
// built along true 3D curves, so they taper with distance and keep their width
// from any angle. Ray brightness after the split comes only from the model's
// returned alternatives; teams it did not rank fall back to a faint trace.
const RAY_COUNT = 12; // 11 team rays + the incoming story ray (index 11)
const RAY_SEGMENTS = 40;
const SPECTRUM = [
  0x9b88ff, 0x8d8fff, 0x8199ff, 0x7aabff, 0x82c0ff, 0x9fd6ff, 0xc9e3ff,
  0xe2d9ff, 0xf1cde8, 0xffcdbd, 0xffc79c,
];
const rayVertex = `
  attribute vec3 aPrev, aNext;
  attribute float aSide, aAlong, aRay;
  uniform float uReach[${RAY_COUNT}], uPower[${RAY_COUNT}], uWidth[${RAY_COUNT}], uFlow[${RAY_COUNT}];
  uniform vec3 uColor[${RAY_COUNT}];
  uniform vec2 uResolution;
  varying float vAlong, vSide, vReach, vPower, vFlow, vFade;
  varying vec3 vColor;
  void main() {
    int r = int(aRay + .5);
    mat4 m = projectionMatrix * modelViewMatrix;
    vec4 c = m * vec4(position, 1.), p = m * vec4(aPrev, 1.), n = m * vec4(aNext, 1.);
    vec2 aspect = vec2(uResolution.x / uResolution.y, 1.);
    vec2 dir = (n.xy / n.w - p.xy / p.w) * aspect;
    dir = length(dir) > 1e-5 ? normalize(dir) : vec2(1., 0.);
    vec2 normal = vec2(-dir.y, dir.x);
    normal.x /= aspect.x;
    float w = max(uWidth[r] * projectionMatrix[1][1], 2.4 / uResolution.y * c.w);
    c.xy += normal * aSide * w;
    gl_Position = c;
    vAlong = aAlong;
    vSide = aSide;
    vReach = uReach[r];
    vPower = uPower[r];
    vFlow = uFlow[r];
    vColor = uColor[r];
    vFade = clamp(1.3 - (c.w - 6.) / 9., .35, 1.);
  }
`;
const rayFragment = `
  uniform float uTime;
  varying float vAlong, vSide, vReach, vPower, vFlow, vFade;
  varying vec3 vColor;
  void main() {
    if (vAlong > vReach || vPower < .002) discard;
    float s2 = vSide * vSide;
    float core = exp(-s2 * 26.);
    float haze = exp(-s2 * 3.) * .3;
    float tipDistance = (vReach - vAlong) / .03;
    float tip = vReach < .995 ? exp(-tipDistance * tipDistance) : 0.;
    float packet = pow(.5 + .5 * sin(vAlong * 30. - uTime * 4.2), 18.) * vFlow;
    float ends = smoothstep(0., .12, vAlong) * (1. - smoothstep(.9, 1., vAlong) * .7);
    float a = (core * (1. + packet * 2.2) + haze + tip * 2.4) * vPower * ends * vFade;
    gl_FragColor = vec4(vColor * (.75 + core * 1.2 + tip * 1.8 + packet * core * 1.6), clamp(a, 0., 1.));
  }
`;
// Light carried along the winning ray (and into the glass along the story ray).
const streamVertex = `
  attribute float aSeed, aLane;
  uniform vec3 uA0, uB0, uC0, uA1, uB1, uC1;
  uniform float uTime, uPixelRatio;
  varying float vFade, vLane;
  vec3 bez(vec3 a, vec3 b, vec3 c, float t) {
    float u = 1. - t;
    return u * u * a + 2. * u * t * b + t * t * c;
  }
  void main() {
    float t = fract(aSeed * 7.31 + uTime * (aLane < .5 ? .2 : .14) * (.7 + aSeed * .6));
    vec3 p = aLane < .5 ? bez(uA0, uB0, uC0, t) : bez(uA1, uB1, uC1, t);
    float j = aSeed * 6.2831;
    p += vec3(cos(j * 3.), sin(j * 5.), sin(j * 2.)) * .04 * (.35 + sin(t * 3.1416));
    vec4 mv = modelViewMatrix * vec4(p, 1.);
    gl_Position = projectionMatrix * mv;
    gl_PointSize = clamp((1.3 + fract(aSeed * 13.) * 1.9) * uPixelRatio * (7. / max(2., -mv.z)), 1., 5.);
    vFade = sin(t * 3.1416);
    vLane = aLane;
  }
`;
const streamFragment = `
  uniform float uOpacity, uLane0, uLane1;
  uniform vec3 uColor;
  varying float vFade, vLane;
  void main() {
    vec2 p = gl_PointCoord - .5;
    float d = dot(p, p);
    if (d > .25) discard;
    gl_FragColor = vec4(uColor * 1.6, exp(-d * 18.) * vFade * uOpacity * (vLane < .5 ? uLane0 : uLane1));
  }
`;
// Every destination is a Blender (Cycles) render: a 36-frame turntable packed
// into a 6x6 sheet and crossfaded frame to frame as the object turns, so the
// object really rotates with the camera instead of being a flat picture. The
// frames were tone-mapped in Blender; the shader inverts three's ACES curve so
// after the output pass they appear exactly as rendered (highlights included,
// which then bloom like the rest of the scene's light).
const OBJECT_FRAMES = 36,
  OBJECT_COLS = 6,
  OBJECT_SWEEP = 24,
  OBJECT_SIZE = 0.55,
  OBJECT_HALF = 0.235;
const objectVertex = `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
  }
`;
const objectFragment = `
  uniform sampler2D uLow, uHigh;
  uniform float uFrame, uHighMix, uOpacity, uBright, uTintAmount, uExposure;
  uniform vec3 uTint;
  uniform mat3 uInvOut, uInvIn;
  varying vec2 vUv;
  vec4 cell(sampler2D map, float f) {
    float col = mod(f, ${OBJECT_COLS}.), row = floor(f / ${OBJECT_COLS}.);
    return texture2D(map, vec2((col + vUv.x) / ${OBJECT_COLS}., (row + 1. - vUv.y) / ${OBJECT_COLS}.));
  }
  vec4 turn(sampler2D map) {
    float f0 = floor(uFrame), k = uFrame - f0;
    return mix(cell(map, f0), cell(map, min(f0 + 1., ${OBJECT_FRAMES - 1}.)), k);
  }
  vec3 inverseAces(vec3 y) {
    vec3 x = clamp(uInvOut * y, 0., .985);
    vec3 A = 1. - .983729 * x, B = .0245786 - .432951 * x, C = -(.000090537 + .238081 * x);
    vec3 v = (-B + sqrt(max(B * B - 4. * A * C, 0.))) / (2. * A);
    return max(uInvIn * v, 0.) * .6 / uExposure;
  }
  void main() {
    vec4 c = turn(uLow);
    if (uHighMix > .001) c = mix(c, turn(uHigh), uHighMix);
    if (c.a < .002) discard;
    vec3 shown = clamp(c.rgb / c.a, 0., 1.) * mix(vec3(1.), uTint, uTintAmount) * uBright;
    gl_FragColor = vec4(min(inverseAces(shown), vec3(5.)) * c.a, c.a) * uOpacity;
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;
// A far, opaque nebula. Transmission refracts opaque geometry only, so this is
// what the glass bends: without it the glass shows the black void and dies.
const backdropVertex = `
  varying vec3 vWorld;
  void main() {
    vec4 w = modelMatrix * vec4(position, 1.);
    vWorld = w.xyz;
    gl_Position = projectionMatrix * viewMatrix * w;
  }
`;
const backdropFragment = `
  uniform vec3 uBase, uGlow, uWarm;
  uniform vec2 uCenter;
  uniform float uStrength, uRadius;
  varying vec3 vWorld;
  void main() {
    vec2 d = (vWorld.xy - uCenter) / uRadius;
    float glow = exp(-dot(d, d) * 1.5) * uStrength;
    vec2 w = d - vec2(.42, -.3);
    float warm = exp(-dot(w, w) * 4.5) * uStrength * .4;
    gl_FragColor = vec4(uBase + uGlow * glow + uWarm * warm, 1.);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

export default function SignalScene({
  phase = "arrival",
  teams = [],
  issues = [],
  selectedTeam = null,
  onTeamSelect,
  draftSignal = 0,
  resultNeedsReview = false,
  resultKey = null,
  resultAlternatives = [],
  resultConfidence = null,
  activeIssueId = null,
  selectedIssueId = null,
  onIssueHover,
  onIssueSelect,
  workspaceOpen = false,
  motion = true,
  onReady,
  journeyKey = 0,
  activity = null,
  activityStale = false,
  onProgress,
  onTravelReady,
}) {
  const mount = useRef(null),
    labels = useRef([]),
    resultLabel = useRef(null),
    runnerLabels = useRef(new Map()),
    moonLabels = useRef(new Map()),
    seenResults = useRef(new Set());
  const current = useRef({});
  current.current = {
    phase,
    teams,
    issues,
    selectedTeam,
    onTeamSelect,
    draftSignal,
    resultNeedsReview,
    resultKey,
    resultAlternatives,
    activeIssueId,
    onIssueHover,
    onIssueSelect,
    workspaceOpen,
    motion,
    onReady,
    journeyKey,
    activity,
    onProgress,
    onTravelReady,
  };
  const wake = useRef(() => {});
  const [fallback, setFallback] = useState(false);
  useEffect(() => {
    wake.current();
  }, [
    phase,
    teams,
    issues,
    selectedTeam,
    draftSignal,
    resultNeedsReview,
    resultKey,
    resultAlternatives,
    activeIssueId,
    workspaceOpen,
    motion,
    journeyKey,
    activity,
  ]);
  useEffect(() => {
    if (fallback) current.current.onTravelReady?.(journeyKey);
  }, [fallback, journeyKey]);
  useEffect(() => {
    current.current.onIssueHover?.(null);
  }, [selectedTeam]);

  useEffect(() => {
    if (!fallback || phase !== "arrival") return;
    let request = 0,
      attempts = 0;
    const measure = () => {
      request = 0;
      const rect = document
        .querySelector(".home-artwork-band")
        ?.getBoundingClientRect();
      if (window.innerWidth < 700 && rect && rect.height > 0) {
        mount.current?.style.setProperty(
          "--fallback-x",
          `${rect.left + rect.width / 2}px`,
        );
        mount.current?.style.setProperty(
          "--fallback-y",
          `${rect.top + rect.height / 2}px`,
        );
        mount.current?.style.setProperty(
          "--fallback-size",
          `${Math.min(190, rect.height - 20)}px`,
        );
      } else if (++attempts < 30) request = requestAnimationFrame(measure);
    };
    const update = () => {
      attempts = 0;
      cancelAnimationFrame(request);
      measure();
    };
    update();
    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update);
    return () => {
      cancelAnimationFrame(request);
      window.removeEventListener("scroll", update);
      window.removeEventListener("resize", update);
    };
  }, [fallback, phase]);

  useEffect(() => {
    const holder = mount.current;
    let renderer, composer, bloom, grain, environment;
    let frame = 0,
      disposed = false,
      failed = false,
      transitionFrames = 120;
    const assetRequests = new AbortController();
    const stages = new Set();
    let loadDegraded = false,
      progressValue = 0,
      lastProgress = -1;
    const meshesEnabled = !new URLSearchParams(location.search).has(
      "turntables",
    );
    // The entry loader covers the scene only. Team artwork is requested when
    // visible and has its own fade/fallback; it must not block the home screen.
    function reportStage(key, degraded = false) {
      if (disposed || failed) return;
      if (!["renderer", "environment", "shaders"].includes(key)) return;
      stages.add(key);
      loadDegraded ||= degraded;
      const total = 3;
      progressValue = Math.min(100, Math.floor((stages.size / total) * 100));
      if (progressValue !== lastProgress) {
        lastProgress = progressValue;
        current.current.onProgress?.({
          progress: progressValue,
          ready: stages.size >= total,
          degraded: loadDegraded,
        });
      }
    }
    const loadDeadline = setTimeout(() => {
      ["renderer", "environment", "shaders"].forEach((key) => {
        if (!stages.has(key)) reportStage(key, true);
      });
    }, 20000);
    const pendingImages = new Set();
    let retirementTimer = null,
      destroyScene = null;
    const stopAssetLoads = () => {
      assetRequests.abort();
      clearTimeout(loadDeadline);
      pendingImages.forEach((image) => image.removeAttribute("src"));
      pendingImages.clear();
      clearTimeout(retirementTimer);
      retirementTimer = null;
    };
    let last = 0,
      elapsed = 0,
      introTime = 0,
      width = 1,
      height = 1;
    let phaseAge = 0,
      lastPhase = "",
      framesMeasured = 0,
      renderCost = 0,
      frameSpan = 0,
      lastRelease = 0,
      transmissionLevel = 0.02,
      warmed = false,
      qualityReduced = false;
    const fail = () => {
      if (failed || disposed) return;
      failed = true;
      cancelAnimationFrame(frame);
      frame = 0;
      stopAssetLoads();
      [...labels.current, ...moonLabels.current.values()].forEach((label) => {
        if (!label) return;
        ["left", "top", "visibility", "opacity"].forEach((property) => {
          label.style.removeProperty(property);
        });
      });
      ["left", "top", "opacity"].forEach((property) => {
        resultLabel.current?.style.removeProperty(property);
      });
      current.current.onProgress?.({
        progress: 100,
        ready: true,
        degraded: true,
      });
      current.current.onTravelReady?.(current.current.journeyKey);
      setFallback(true);
      current.current.onReady?.();
      // A shader error can arrive inside renderer.render/compile. Dispose only
      // after that call unwinds; the fallback does not need these GPU assets.
      queueMicrotask(() => destroyScene?.());
    };
    // With post-processing the canvas only ever receives one full-screen quad,
    // so its own multisampling would cost memory and a resolve every frame for
    // nothing; the scene itself is multisampled in the composer's target.
    const expectPost =
      typeof WebGL2RenderingContext !== "undefined" &&
      (navigator.hardwareConcurrency || 8) >= 4;
    try {
      renderer = new THREE.WebGLRenderer({
        alpha: false,
        antialias: !expectPost,
        powerPreference: "high-performance",
      });
    } catch {
      fail();
      return;
    }
    renderer.debug.onShaderError = fail;
    if (import.meta.env.DEV) renderer.info.autoReset = false;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.92;
    // Transmission needs a real, opaque scene background: Three r160 replaces
    // transparent clears with white in its refraction buffer.
    renderer.setClearColor(0x07090e, 1);
    renderer.domElement.className = "signal-webgl";
    renderer.domElement.setAttribute("aria-hidden", "true");
    holder.prepend(renderer.domElement);
    reportStage("renderer");
    const mobileInitial = window.innerWidth < 700;
    const lowCapability =
      !renderer.capabilities.isWebGL2 ||
      (navigator.hardwareConcurrency || 8) < 4;
    const count = lowCapability ? 3000 : 24000;
    // Desktop presentations retain Retina resolution, bloom, and all particles.
    // Keep enough geometry for a desktop window even if it starts narrow.
    let pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    renderer.setPixelRatio(pixelRatio);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x07090e);
    scene.fog = new THREE.FogExp2(0x07090e, 0.035);
    const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 60);
    camera.position.set(0, 0, 7.4);
    // A purpose-built dark studio: broad cool reflection, lavender side strip,
    // warm edge, and a restrained rear strip. These are radiance surfaces for
    // the PMREM capture, not geometry displayed in the interactive scene.
    const lightingStudio = new THREE.Scene();
    lightingStudio.background = new THREE.Color(0x08090f);
    const softboxes = [
      {
        size: [3.8, 1.5],
        position: [0, 3.6, 3.4],
        color: 0xe2e6ff,
        intensity: 3,
      },
      {
        size: [0.65, 5.5],
        position: [-3.8, 0.4, 0.8],
        color: 0xb1a3ff,
        intensity: 2.5,
      },
      {
        size: [0.45, 4],
        position: [3.8, -0.8, 1],
        color: 0xffcfa8,
        intensity: 1.6,
      },
      {
        size: [1.1, 3.5],
        position: [0.4, 0.8, -3.8],
        color: 0x809bc8,
        intensity: 0.8,
      },
    ];
    for (const box of softboxes) {
      const surface = new THREE.Mesh(
        new THREE.PlaneGeometry(...box.size),
        new THREE.MeshBasicMaterial({
          color: new THREE.Color(box.color).multiplyScalar(box.intensity),
          side: THREE.DoubleSide,
          toneMapped: false,
        }),
      );
      surface.position.set(...box.position);
      surface.lookAt(0, 0, 0);
      lightingStudio.add(surface);
    }
    const pmrem = new THREE.PMREMGenerator(renderer);
    try {
      environment = pmrem.fromScene(lightingStudio, 0.06);
      scene.environment = environment.texture;
    } catch {
      renderer.dispose();
      renderer.domElement.remove();
      fail();
      return;
    } finally {
      lightingStudio.traverse((object) => {
        object.geometry?.dispose();
        object.material?.dispose();
      });
      lightingStudio.clear();
      pmrem.dispose();
    }
    // The Blender space world (same strips, plus nebula and stars) replaces
    // the quick studio, so the live glass reflects the very light the
    // destination objects were rendered in. Decoding and baking it takes a
    // few frames' worth of work, so the intro waits for it (briefly) rather
    // than stuttering through it; see applyEnvironment().
    const mountedAt = performance.now();
    let environmentBuffer = null,
      environmentSettled = false;
    fetch(`${ASSET_BASE}space/space.hdr`, { signal: assetRequests.signal })
      .then((response) =>
        response.ok &&
        !/text\/html/.test(response.headers.get("content-type") || "")
          ? response.arrayBuffer()
          : null,
      )
      .then((buffer) => {
        if (buffer && !disposed && !failed) {
          environmentBuffer = buffer;
          schedule();
        } else {
          environmentSettled = true;
          reportStage("environment", true);
        }
      })
      .catch(() => {
        environmentSettled = true;
        reportStage("environment", true);
      });
    function applyEnvironment() {
      const buffer = environmentBuffer;
      environmentBuffer = null;
      environmentSettled = true;
      const generator = new THREE.PMREMGenerator(renderer);
      let hdr = null;
      try {
        const data = new RGBELoader().parse(buffer);
        hdr = new THREE.DataTexture(
          data.data,
          data.width,
          data.height,
          THREE.RGBAFormat,
          data.type,
        );
        hdr.colorSpace = THREE.LinearSRGBColorSpace;
        hdr.minFilter = hdr.magFilter = THREE.LinearFilter;
        hdr.generateMipmaps = false;
        hdr.flipY = true;
        hdr.mapping = THREE.EquirectangularReflectionMapping;
        hdr.needsUpdate = true;
        const baked = generator.fromEquirectangular(hdr);
        environment?.dispose();
        environment = baked;
        scene.environment = baked.texture;
      } catch {
        /* keep the studio environment */
      } finally {
        hdr?.dispose();
        generator.dispose();
        reportStage("environment");
      }
    }

    const backdropMaterial = new THREE.ShaderMaterial({
      vertexShader: backdropVertex,
      fragmentShader: backdropFragment,
      uniforms: {
        uBase: { value: new THREE.Color(0x07090e) },
        uGlow: { value: new THREE.Color(0x4a3c9e) },
        uWarm: { value: new THREE.Color(0x7d5236) },
        uCenter: { value: new THREE.Vector2(2, 0) },
        uStrength: { value: 0.045 },
        uRadius: { value: 5 },
      },
      depthWrite: false,
    });
    const backdrop = new THREE.Mesh(
      new THREE.PlaneGeometry(90, 56),
      backdropMaterial,
    );
    backdrop.position.z = -9;
    backdrop.renderOrder = -10;
    backdrop.frustumCulled = false;
    scene.add(backdrop);

    const artwork = new THREE.Group(),
      sculpture = new THREE.Group(),
      halo = new THREE.Group();
    scene.add(artwork);
    artwork.add(sculpture, halo);
    // Light inside the glass: it brightens as the story is understood.
    const coreLight = new THREE.PointLight(0xbcaaff, 0, 5, 1.6);
    artwork.add(coreLight);
    const silver = new THREE.MeshPhysicalMaterial({
      color: 0xffffff,
      metalness: 0.96,
      roughness: 0.11,
      clearcoat: 1,
      clearcoatRoughness: 0.025,
      envMapIntensity: 1.35,
      transmission: 0,
      thickness: 0.48,
      ior: 1.52,
      attenuationColor: new THREE.Color(0xf2efff),
      attenuationDistance: 4,
      iridescence: 0.08,
      iridescenceIOR: 1.35,
      iridescenceThicknessRange: [140, 440],
      side: THREE.DoubleSide,
    });
    const arrivalPulse = {
      uArrivalPulse: { value: 0 },
      uMaterialize: { value: 1 },
      uPulseRadius: { value: 0 },
      uGlassGlow: { value: 0 },
    };
    let introMaterial = true;
    silver.onBeforeCompile = (shader) => {
      guardTransmissionMips(shader);
      Object.assign(shader.uniforms, arrivalPulse);
      shader.vertexShader = shader.vertexShader
        .replace(
          "#include <common>",
          "#include <common>\nvarying vec3 vGlassPosition;",
        )
        .replace(
          "#include <begin_vertex>",
          "#include <begin_vertex>\nvGlassPosition = position;",
        );
      shader.fragmentShader = shader.fragmentShader
        .replace(
          "#include <common>",
          "#include <common>\nvarying vec3 vGlassPosition; uniform float uArrivalPulse, uPulseRadius, uGlassGlow, uMaterialize;",
        )
        .replace(
          "#include <emissivemap_fragment>",
          // A grazing-angle rim keeps clear glass luminous against the void.
          `#include <emissivemap_fragment>\nfloat pulseDistance = (length(vGlassPosition.xy) - uPulseRadius) / .18; float pulseBand = exp(-pulseDistance * pulseDistance); totalEmissiveRadiance += vec3(.5,.65,1.) * pulseBand * uArrivalPulse;\nfloat glassRim = pow(${glassFacing}, 2.6); totalEmissiveRadiance += vec3(.62,.56,1.) * glassRim * uGlassGlow;`,
        );
      if (introMaterial)
        shader.fragmentShader = shader.fragmentShader.replace(
          "#include <dithering_fragment>",
          "#include <dithering_fragment>\nfloat grain = fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453); if(grain > uMaterialize) discard;",
        );
    };
    silver.customProgramCacheKey = () =>
      `claricase-glass-safe-mips-v4-${introMaterial ? "intro" : "steady"}`;
    const pearl = new THREE.MeshPhysicalMaterial({
      color: 0xa7a0e8,
      metalness: 0.85,
      roughness: 0.16,
      clearcoat: 1,
      envMapIntensity: 1.5,
    });
    const ribbons = Array.from({ length: 3 }, (_, i) => {
      const mesh = new THREE.Mesh(
        ribbonGeometry(
          (i * Math.PI * 2) / 3,
          ((i + 1) * Math.PI * 2) / 3,
          mobileInitial ? 60 : 100,
        ),
        silver,
      );
      sculpture.add(mesh);
      return mesh;
    });
    [1.65, 1.9, 2.1].forEach((r, i) => {
      const torus = new THREE.Mesh(
        new THREE.TorusGeometry(
          r,
          i === 0 ? 0.012 : 0.005,
          8,
          128,
          Math.PI * (i === 0 ? 1.75 : 1.3),
        ),
        i === 0
          ? pearl
          : new THREE.MeshBasicMaterial({
              color: 0x8b87a9,
              transparent: true,
              opacity: 0.23,
            }),
      );
      torus.rotation.set(0.95 + i * 0.3, -0.1 + i * 0.36, i * 2.2);
      halo.add(torus);
    });
    scene.add(new THREE.AmbientLight(0x8c8ca8, 0.25));
    const key = new THREE.DirectionalLight(0xe9e7ff, 3.4);
    key.position.set(-3, 4, 5);
    scene.add(key);
    const rim = new THREE.PointLight(0x8d88ff, 28, 18);
    rim.position.set(3, 1, -1);
    scene.add(rim);
    const warm = new THREE.PointLight(0xffcbaa, 12, 18);
    warm.position.set(-3, -2, 2);
    scene.add(warm);
    const glow = glowTexture();
    const aura = new THREE.Sprite(
      new THREE.SpriteMaterial({
        map: glow,
        color: 0x5655a6,
        transparent: true,
        opacity: 0.17,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
    );
    aura.scale.set(7, 7, 1);
    aura.position.z = -2.2;
    artwork.add(aura);

    let seed = 2209;
    const random = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };
    const scatter = new Float32Array(count * 3),
      target = new Float32Array(count * 3),
      seeds = new Float32Array(count);
    const surfaces = ribbons.map((r) => r.geometry.attributes.position);
    for (let i = 0; i < count; i++) {
      scatter.set(
        [(random() - 0.5) * 17, (random() - 0.5) * 10, (random() - 0.5) * 8],
        i * 3,
      );
      const surface = surfaces[i % surfaces.length],
        n = Math.floor(random() * surface.count);
      target.set([surface.getX(n), surface.getY(n), surface.getZ(n)], i * 3);
      seeds[i] = random();
    }
    const particleGeometry = new THREE.BufferGeometry();
    particleGeometry.setAttribute(
      "position",
      new THREE.BufferAttribute(scatter, 3),
    );
    particleGeometry.setAttribute(
      "aTarget",
      new THREE.BufferAttribute(target, 3),
    );
    particleGeometry.setAttribute("aSeed", new THREE.BufferAttribute(seeds, 1));
    const particleMaterial = new THREE.ShaderMaterial({
      vertexShader: particleVertex,
      fragmentShader: particleFragment,
      uniforms: {
        uTime: { value: 0 },
        uAssembly: { value: 0 },
        uDrift: { value: 0 },
        uPointerStrength: { value: 0 },
        uPixelRatio: { value: pixelRatio },
        uPointer: { value: new THREE.Vector3(0, 0, -30) },
        uTargetMatrix: { value: new THREE.Matrix4() },
        uOpacity: { value: 0.25 },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const field = new THREE.Points(particleGeometry, particleMaterial);
    field.frustumCulled = false;
    scene.add(field);

    const satellites = new THREE.Group();
    scene.add(satellites);
    // Each team is its own Blender-rendered object (see objectFragment). Small
    // sheets serve the fan and the ring; a large sheet takes over, frame for
    // frame, whenever an object is brought forward.
    const objectGeometry = new THREE.PlaneGeometry(OBJECT_SIZE, OBJECT_SIZE);
    const emptySheet = new THREE.DataTexture(new Uint8Array(4), 1, 1);
    emptySheet.needsUpdate = true;
    // Inverses of three's ACES input/output matrices (column-major, as in GLSL).
    const acesInverseOut = new THREE.Matrix3()
      .fromArray([
        1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367,
        -0.00605, 1.07602,
      ])
      .invert();
    const acesInverseIn = new THREE.Matrix3()
      .fromArray([
        0.59719, 0.076, 0.0284, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566,
        0.83777,
      ])
      .invert();
    const sheets = new Map();
    let sheetCacheDirty = false;
    // Chrome and Firefox decode ImageBitmaps off the main thread. Safari's
    // createImageBitmap ignores some of these options (three's own glTF loader
    // avoids it there too), so Safari decodes an <img> ahead of time instead,
    // which keeps the decode out of the frame that uploads it.
    const safari = /^((?!chrome|android|crios|fxios|edg).)*safari/i.test(
      navigator.userAgent,
    );
    const useBitmap = typeof createImageBitmap === "function" && !safari;
    // Decoded sheets wait here and go to the GPU one per frame.
    const uploads = [];
    // `size` is sm (fan, ring), md (phones' close-up) or lg (desktop close-up).
    function sheet(teamId, size) {
      if (!teamId || disposed || failed) return null;
      const key = `${teamId}.${size}`;
      let entry = sheets.get(key);
      if (entry) return entry;
      const side = size === "lg" ? 3840 : size === "md" ? 1920 : 768;
      entry = {
        key,
        texture: null,
        uploaded: false,
        size,
        lastUsed: performance.now() / 1000,
        bytes: sheetBytes(side, side),
      };
      sheets.set(key, entry);
      sheetCacheDirty = true;
      const request = new AbortController();
      const abort = () => request.abort();
      assetRequests.signal.addEventListener("abort", abort, { once: true });
      const detachAbort = () =>
        assetRequests.signal.removeEventListener("abort", abort);
      entry.cancelLoad = () => {
        request.abort();
        detachAbort();
      };
      const url = `${ASSET_BASE}objects/${key}.webp`;
      const ready = (texture) => {
        if (disposed || failed || sheets.get(key) !== entry) {
          texture.image?.close?.();
          texture.dispose();
          return;
        }
        texture.colorSpace = THREE.SRGBColorSpace;
        texture.flipY = false;
        texture.generateMipmaps = true;
        texture.minFilter = THREE.LinearMipmapLinearFilter;
        texture.magFilter = THREE.LinearFilter;
        texture.anisotropy = Math.min(
          4,
          renderer.capabilities.getMaxAnisotropy(),
        );
        texture.needsUpdate = true;
        entry.texture = texture;
        if (size === "sm") reportStage(key);
        entry.bytes = sheetBytes(texture.image.width, texture.image.height);
        sheetCacheDirty = true;
        // Small sheets queue for upload (a few ms each, one per frame); large
        // ones upload only once the reveal has finished.
        if (size === "sm") uploads.push(entry);
        else scheduleSheetRetirement();
        transitionFrames = Math.max(transitionFrames, 30);
        schedule();
      };
      if (useBitmap)
        fetch(url, { signal: request.signal, credentials: "same-origin" })
          .then((response) => {
            if (!response.ok) throw new Error("Team artwork unavailable");
            return response.blob();
          })
          .then((blob) => {
            if (disposed || failed || request.signal.aborted) return null;
            // These match ImageBitmapLoader's decoding options exactly.
            return createImageBitmap(blob, {
              imageOrientation: "none",
              premultiplyAlpha: "premultiply",
              colorSpaceConversion: "none",
            });
          })
          .then((bitmap) => {
            if (bitmap) ready(new THREE.Texture(bitmap));
          })
          .catch(() => {
            entry.failed = true;
            if (size === "sm") reportStage(key, true);
          })
          .finally(detachAbort);
      else {
        const image = new Image();
        entry.cancelLoad = () => {
          request.abort();
          detachAbort();
          image.removeAttribute("src");
          pendingImages.delete(image);
        };
        pendingImages.add(image);
        image.decoding = "async";
        image.src = url;
        image
          .decode()
          .then(
            () => {
              const texture = new THREE.Texture(image);
              texture.premultiplyAlpha = true;
              ready(texture);
            },
            () => {
              entry.failed = true;
              if (size === "sm") reportStage(key, true);
            },
          )
          .finally(() => {
            pendingImages.delete(image);
            detachAbort();
          });
      }
      return entry;
    }
    // three uploads WebGL2 textures with texStorage2D + texSubImage2D, which
    // Chrome serves through a slow copy for ImageBitmaps: ~70 ms for a large
    // sheet against ~8 ms for a plain texImage2D. Sheets are uploaded here
    // and handed to three as already-current textures; binding goes through
    // three's state so its texture cache stays truthful.
    const gl = renderer.getContext();
    const anisotropic = renderer.extensions.has(
      "EXT_texture_filter_anisotropic",
    )
      ? renderer.extensions.get("EXT_texture_filter_anisotropic")
      : null;
    function uploadSheet(entry) {
      try {
        return uploadSheetTexture(entry);
      } catch {
        fail();
        return false;
      }
    }
    function uploadSheetTexture(entry) {
      const texture = entry.texture;
      if (!texture || entry.uploaded || disposed || failed) return false;
      if (!renderer.capabilities.isWebGL2) {
        renderer.initTexture(texture);
        entry.uploaded = true;
        return true;
      }
      const glTexture = gl.createTexture();
      if (!glTexture)
        throw new Error("Unable to allocate team artwork texture");
      // Register ownership before uploading so cleanup also sees a texture
      // whose upload was interrupted by a context loss or decoding failure.
      const properties = renderer.properties.get(texture);
      properties.__webglTexture = glTexture;
      properties.__ownUpload = true;
      renderer.state.bindTexture(gl.TEXTURE_2D, glTexture);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.pixelStorei(
        gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,
        texture.premultiplyAlpha,
      );
      gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.SRGB8_ALPHA8,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        texture.image,
      );
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.pixelStorei(
        gl.UNPACK_COLORSPACE_CONVERSION_WEBGL,
        gl.BROWSER_DEFAULT_WEBGL,
      );
      gl.texParameteri(
        gl.TEXTURE_2D,
        gl.TEXTURE_MIN_FILTER,
        gl.LINEAR_MIPMAP_LINEAR,
      );
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      if (anisotropic)
        gl.texParameterf(
          gl.TEXTURE_2D,
          anisotropic.TEXTURE_MAX_ANISOTROPY_EXT,
          Math.min(4, renderer.capabilities.getMaxAnisotropy()),
        );
      gl.generateMipmap(gl.TEXTURE_2D);
      properties.__webglInit = true;
      properties.__version = texture.version;
      entry.uploaded = true;
      return true;
    }
    function releaseSheet(entry) {
      entry.cancelLoad?.();
      const texture = entry.texture;
      if (!texture) return;
      const properties = renderer.properties.get(texture);
      if (properties.__ownUpload) {
        gl.deleteTexture(properties.__webglTexture);
        renderer.properties.remove(texture);
      } else texture.dispose();
      texture.image?.close?.();
      entry.texture = null;
      entry.uploaded = false;
    }
    function scheduleSheetRetirement() {
      if (retirementTimer !== null || disposed || failed) return;
      retirementTimer = setTimeout(() => {
        retirementTimer = null;
        if (disposed || failed) return;
        retireUnusedSheets(performance.now() / 1000);
        if (
          [...sheets.values()].some(
            (entry) => entry.size !== "sm" && entry.texture,
          )
        )
          scheduleSheetRetirement();
      }, 2000);
    }
    const moonGeometry = new THREE.SphereGeometry(0.018, 8, 6);
    const moonMaterial = new THREE.MeshBasicMaterial({ color: 0xc0b4f4 });
    const activeMoonMaterial = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      toneMapped: false,
    });
    const orbitMaterial = new THREE.LineBasicMaterial({
      color: 0xa598d1,
      transparent: true,
      opacity: 0.19,
    });
    const orbitGeometry = new THREE.BufferGeometry().setFromPoints(
      Array.from(
        { length: 65 },
        (_, i) =>
          new THREE.Vector3(
            Math.cos((i / 64) * Math.PI * 2),
            Math.sin((i / 64) * Math.PI * 2),
            0,
          ),
      ),
    );
    const nodes = Array.from({ length: 11 }, (_, i) => {
      const group = new THREE.Group();
      const material = new THREE.ShaderMaterial({
        vertexShader: objectVertex,
        fragmentShader: objectFragment,
        uniforms: {
          uLow: { value: emptySheet },
          uHigh: { value: emptySheet },
          uFrame: { value: (OBJECT_FRAMES - 1) / 2 },
          uHighMix: { value: 0 },
          uOpacity: { value: 1 },
          uBright: { value: 1 },
          uTint: { value: new THREE.Color(0xffffff) },
          uTintAmount: { value: 0 },
          uExposure: { value: renderer.toneMappingExposure },
          uInvOut: { value: acesInverseOut },
          uInvIn: { value: acesInverseIn },
        },
        transparent: true,
        premultipliedAlpha: true,
        depthWrite: false,
      });
      const dot = new THREE.Mesh(objectGeometry, material);
      dot.renderOrder = 3;
      const flare = new THREE.Sprite(
        new THREE.SpriteMaterial({
          map: glow,
          color: 0xa99aff,
          transparent: true,
          opacity: 0.2,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
        }),
      );
      flare.renderOrder = 2;
      flare.position.z = -0.06;
      flare.scale.setScalar(0.6);
      const moons = new THREE.Group();
      const orbit = new THREE.Line(orbitGeometry, orbitMaterial);
      orbit.scale.setScalar(0.38);
      orbit.rotation.x = 0.65;
      group.add(flare, dot, moons, orbit);
      group.visible = false;
      group.scale.setScalar(0.001);
      satellites.add(group);
      return {
        group,
        dot,
        flare,
        moons,
        orbit,
        teamId: null,
        low: null,
        high: null,
        pendingHigh: null,
        highMix: 0,
        live: null,
        meshState: meshesEnabled ? "idle" : "fallback",
        artworkOpacity: 0,
        closeSince: 0,
        frame: (OBJECT_FRAMES - 1) / 2,
        bright: 0.94,
        issueIds: [],
        presence: 0,
        power: 0,
        phase: i * 1.7,
      };
    });
    let meshLoads = 0;
    function requestMesh(node, team) {
      if (
        !team ||
        !MESH_TEAMS.has(team) ||
        node.meshState !== "idle" ||
        meshLoads >= 2
      )
        return;
      node.meshState = "loading";
      meshLoads++;
      const controller = new AbortController();
      const abort = () => controller.abort();
      assetRequests.signal.addEventListener("abort", abort, { once: true });
      const timeout = setTimeout(abort, 15000);
      let pendingRoot = null;
      loadTeamMesh(team, ASSET_BASE, controller.signal)
        .then(async (root) => {
          if (disposed || failed) {
            disposeMesh(root);
            return;
          }
          pendingRoot = root;
          // Compile fade and settled variants before putting the artwork on
          // screen; opaque parts still participate in native glass refraction.
          setTeamOpacity(root, 1);
          await renderer.compileAsync(root, camera, scene);
          if (disposed || failed || controller.signal.aborted)
            throw new DOMException("Aborted", "AbortError");
          setTeamOpacity(root, 0);
          await renderer.compileAsync(root, camera, scene);
          if (disposed || failed || controller.signal.aborted)
            throw new DOMException("Aborted", "AbortError");
          node.live = root;
          node.meshState = "ready";
          node.group.add(root);
          pendingRoot = null;
          root.visible = false;
        })
        .catch(() => {
          if (pendingRoot) disposeMesh(pendingRoot);
          node.meshState = "fallback";
        })
        .finally(() => {
          clearTimeout(timeout);
          assetRequests.signal.removeEventListener("abort", abort);
          meshLoads--;
          transitionFrames = 120;
          schedule();
        });
    }
    const sparkPositions = new Float32Array(11 * 24 * 3);
    const sparkGeometry = new THREE.BufferGeometry();
    sparkGeometry.setAttribute(
      "position",
      new THREE.BufferAttribute(sparkPositions, 3).setUsage(
        THREE.DynamicDrawUsage,
      ),
    );
    const sparkMaterial = new THREE.PointsMaterial({
      color: 0xffc990,
      size: 0.018,
      map: glow,
      transparent: true,
      opacity: 0.8,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const sparks = new THREE.Points(sparkGeometry, sparkMaterial);
    sparks.frustumCulled = false;
    scene.add(sparks);
    let activitySource = null,
      activityMap = new Map(),
      activityMaximum = 0;
    let cameraJourney = "",
      journeyAge = JOURNEY_SECONDS,
      arrivalNotified = false;
    const journeyStart = camera.position.clone();
    let lastIssues = null;
    const rayPoints = RAY_SEGMENTS + 1,
      rayVertices = RAY_COUNT * rayPoints * 2;
    const rayPositions = new Float32Array(rayVertices * 3),
      rayPrevious = new Float32Array(rayVertices * 3),
      rayNext = new Float32Array(rayVertices * 3),
      raySides = new Float32Array(rayVertices),
      rayAlong = new Float32Array(rayVertices),
      rayIds = new Float32Array(rayVertices),
      rayIndices = [];
    for (let r = 0; r < RAY_COUNT; r++)
      for (let i = 0; i < rayPoints; i++) {
        const v = (r * rayPoints + i) * 2;
        raySides[v] = -1;
        raySides[v + 1] = 1;
        rayAlong[v] = rayAlong[v + 1] = i / RAY_SEGMENTS;
        rayIds[v] = rayIds[v + 1] = r;
        if (i < RAY_SEGMENTS)
          rayIndices.push(v, v + 1, v + 2, v + 1, v + 3, v + 2);
      }
    const rayGeometry = new THREE.BufferGeometry();
    const dynamic = (array) =>
      new THREE.BufferAttribute(array, 3).setUsage(THREE.DynamicDrawUsage);
    rayGeometry.setAttribute("position", dynamic(rayPositions));
    rayGeometry.setAttribute("aPrev", dynamic(rayPrevious));
    rayGeometry.setAttribute("aNext", dynamic(rayNext));
    rayGeometry.setAttribute("aSide", new THREE.BufferAttribute(raySides, 1));
    rayGeometry.setAttribute("aAlong", new THREE.BufferAttribute(rayAlong, 1));
    rayGeometry.setAttribute("aRay", new THREE.BufferAttribute(rayIds, 1));
    rayGeometry.setIndex(rayIndices);
    const rayUniforms = {
      uReach: { value: new Float32Array(RAY_COUNT) },
      uPower: { value: new Float32Array(RAY_COUNT) },
      uWidth: { value: new Float32Array(RAY_COUNT).fill(0.012) },
      uFlow: { value: new Float32Array(RAY_COUNT) },
      uColor: {
        value: Array.from(
          { length: RAY_COUNT },
          (_, i) =>
            new THREE.Color(i < SPECTRUM.length ? SPECTRUM[i] : 0xcdc0ff),
        ),
      },
      uResolution: { value: new THREE.Vector2(1, 1) },
      uTime: { value: 0 },
    };
    const rays = new THREE.Mesh(
      rayGeometry,
      new THREE.ShaderMaterial({
        vertexShader: rayVertex,
        fragmentShader: rayFragment,
        uniforms: rayUniforms,
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
      }),
    );
    rays.frustumCulled = false;
    rays.visible = false;
    scene.add(rays);
    const curvePoints = Array.from(
      { length: rayPoints },
      () => new THREE.Vector3(),
    );
    const rayStart = Array.from(
        { length: RAY_COUNT },
        () => new THREE.Vector3(),
      ),
      rayControl = Array.from({ length: RAY_COUNT }, () => new THREE.Vector3()),
      rayEnd = Array.from({ length: RAY_COUNT }, () => new THREE.Vector3());
    function writeRay(r) {
      const a = rayStart[r],
        b = rayControl[r],
        c = rayEnd[r];
      for (let i = 0; i < rayPoints; i++) {
        const t = i / RAY_SEGMENTS,
          u = 1 - t;
        curvePoints[i].set(
          u * u * a.x + 2 * u * t * b.x + t * t * c.x,
          u * u * a.y + 2 * u * t * b.y + t * t * c.y,
          u * u * a.z + 2 * u * t * b.z + t * t * c.z,
        );
      }
      for (let i = 0; i < rayPoints; i++) {
        const v = (r * rayPoints + i) * 2,
          point = curvePoints[i],
          before = curvePoints[Math.max(0, i - 1)],
          after = curvePoints[Math.min(RAY_SEGMENTS, i + 1)];
        for (const k of [v, v + 1]) {
          point.toArray(rayPositions, k * 3);
          before.toArray(rayPrevious, k * 3);
          after.toArray(rayNext, k * 3);
        }
      }
    }
    const streamCount = mobileInitial || lowCapability ? 160 : 420;
    const streamSeeds = new Float32Array(streamCount),
      streamLanes = new Float32Array(streamCount);
    for (let i = 0; i < streamCount; i++) {
      streamSeeds[i] = random();
      streamLanes[i] = i % 3 === 0 ? 0 : 1;
    }
    const streamGeometry = new THREE.BufferGeometry();
    // Positions are computed in the shader; this attribute only sets the count.
    streamGeometry.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(streamCount * 3), 3),
    );
    streamGeometry.setAttribute(
      "aSeed",
      new THREE.BufferAttribute(streamSeeds, 1),
    );
    streamGeometry.setAttribute(
      "aLane",
      new THREE.BufferAttribute(streamLanes, 1),
    );
    const streamMaterial = new THREE.ShaderMaterial({
      vertexShader: streamVertex,
      fragmentShader: streamFragment,
      uniforms: {
        uA0: { value: new THREE.Vector3() },
        uB0: { value: new THREE.Vector3() },
        uC0: { value: new THREE.Vector3() },
        uA1: { value: new THREE.Vector3() },
        uB1: { value: new THREE.Vector3() },
        uC1: { value: new THREE.Vector3() },
        uTime: { value: 0 },
        uPixelRatio: { value: pixelRatio },
        uOpacity: { value: 0 },
        uLane0: { value: 0 },
        uLane1: { value: 0 },
        uColor: { value: new THREE.Color(0xd8ceff) },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const stream = new THREE.Points(streamGeometry, streamMaterial);
    stream.frustumCulled = false;
    stream.visible = false;
    scene.add(stream);

    const usePost = !lowCapability;
    try {
      if (usePost) {
        // The renderer's own antialiasing does not reach an offscreen target,
        // so the scene is drawn into a multisampled one. Only that target
        // needs samples: Render and Bloom passes draw into readBuffer without
        // swapping, Grain and Output swap once each, so the scene lands in
        // renderTarget2 every frame and renderTarget1 only ever receives the
        // full-screen grain quad. Keep that balance if passes change.
        const plain = new THREE.WebGLRenderTarget(1, 1, {
          type: THREE.HalfFloatType,
          depthBuffer: false,
        });
        plain.texture.name = "EffectComposer.rt1";
        composer = new EffectComposer(renderer, plain);
        composer.renderTarget2.dispose();
        composer.renderTarget2 = composer.readBuffer =
          new THREE.WebGLRenderTarget(1, 1, {
            type: THREE.HalfFloatType,
            samples: renderer.capabilities.isWebGL2 ? 4 : 0,
          });
        composer.renderTarget2.texture.name = "EffectComposer.rt2";
        composer.setPixelRatio(pixelRatio);
        composer.addPass(new RenderPass(scene, camera));
        bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.16, 0.48, 1.12);
        // A specular glint can exceed half-float range; one infinite pixel
        // spreads through the blur mips and comes out of ACES as a flashing
        // black block. Clamping what feeds the bloom keeps it finite.
        bloom.materialHighPassFilter.fragmentShader =
          bloom.materialHighPassFilter.fragmentShader.replace(
            "vec4 texel = texture2D( tDiffuse, vUv );",
            "vec4 texel = clamp( texture2D( tDiffuse, vUv ), 0., 32. );",
          );
        bloom.enabled = !mobileInitial;
        composer.addPass(bloom);
        grain = new ShaderPass(grainShader);
        composer.addPass(grain);
        composer.addPass(new OutputPass());
      }
    } catch {
      composer?.dispose();
      composer = null;
    }
    const pointer = new THREE.Vector2(),
      pointerLast = new THREE.Vector2(),
      rotation = new THREE.Vector2(),
      dragTarget = new THREE.Vector2();
    const cameraTarget = new THREE.Vector3(0, 0, 7.4),
      artworkTarget = new THREE.Vector3(),
      projected = new THREE.Vector3(),
      tmp = new THREE.Vector3();
    let dragging = false,
      previousX = 0,
      previousY = 0,
      spin = 0,
      haloSpin = 0,
      angularSpeed = 0.075,
      drift = 0,
      driftVelocity = 0.006,
      pointerStrength = 0;
    let burstAge = Infinity,
      moonOrbitPhase = 0,
      lastSelectedTeam = null,
      resultPresence = 0,
      lastAlternatives = null,
      alternatives = new Map(),
      backdropStrength = 0.045;
    const nodeDestinations = nodes.map(() => new THREE.Vector3());
    const rayTargetPower = new Float32Array(RAY_COUNT),
      knotHome = new THREE.Vector3(),
      heroHome = new THREE.Vector3(),
      fanPoint = new THREE.Vector3(),
      storySource = new THREE.Vector3(),
      white = new THREE.Color(0xffffff),
      amber = new THREE.Color(0xf0b979),
      tint = new THREE.Color();
    // Eleven slots receding behind and beside the glass, swaying gently about
    // its vertical axis so the depth is always legible through parallax.
    function fanSlot(out, i, origin, size, sway) {
      const phi = 1.05 - (2.1 * i) / 10,
        depth = -0.35 - 2.7 * ((i * 0.618034) % 1),
        reach = 1.5 + 0.3 * Math.cos(phi * 2),
        x = reach * Math.cos(phi) * 0.9 + 0.4,
        c = Math.cos(sway),
        s = Math.sin(sway);
      return out.set(
        origin.x + (x * c - depth * s) * size,
        origin.y + reach * Math.sin(phi) * 1.05 * size,
        origin.z + (x * s + depth * c) * size,
      );
    }
    function schedule() {
      if (!disposed && !failed && !document.hidden && !frame)
        frame = requestAnimationFrame(animate);
    }
    let layoutDirty = true;
    let lastViewport = null;
    let labelBounds = { left: 12, right: 12, top: 12, bottom: 12 };
    let labelObstacles = [];
    const labelCamera = camera.clone();
    let labelLayoutVersion = 0,
      layoutSignature = "",
      atlasPlanKey = "";
    let atlasLabelPlan = [];
    function rememberLabelSize(label, size) {
      const previous = labelMeasurements.get(label);
      if (
        !previous ||
        Math.abs(previous.width - size.width) > 0.5 ||
        Math.abs(previous.height - size.height) > 0.5
      ) {
        labelMeasurements.set(label, size);
        labelLayoutVersion++;
      }
    }
    function resize() {
      layoutDirty = true;
      const next = sceneViewport({
        width: holder.clientWidth,
        height: holder.clientHeight,
        devicePixelRatio: window.devicePixelRatio,
        lowCapability,
        mobileQualityReduced: qualityReduced,
      });
      width = next.width;
      height = next.height;
      // ResizeObserver can fire without a size change. Avoid reallocating the
      // full-resolution render targets (and their depth/bloom buffers) then.
      if (!lastViewport || next.pixelRatio !== lastViewport.pixelRatio) {
        pixelRatio = next.pixelRatio;
        renderer.setPixelRatio(pixelRatio);
        composer?.setPixelRatio(pixelRatio);
        particleMaterial.uniforms.uPixelRatio.value = pixelRatio;
        streamMaterial.uniforms.uPixelRatio.value = pixelRatio;
      }
      if (
        !lastViewport ||
        width !== lastViewport.width ||
        height !== lastViewport.height
      ) {
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
        renderer.setSize(width, height, false);
        composer?.setSize(width, height);
        rayUniforms.uResolution.value.set(width, height);
      }
      particleGeometry.setDrawRange(0, Math.min(count, next.particles));
      if (bloom) bloom.enabled = next.bloom;
      lastViewport = next;
      if (import.meta.env.DEV)
        renderer.domElement.dataset.renderSettings = JSON.stringify({
          ...next,
          bloom: Boolean(bloom?.enabled),
        });
      transitionFrames = 120;
      schedule();
    }
    const labelMeasurements = new WeakMap();
    const observedLabels = new Set();
    const labelObserver = new ResizeObserver((entries) => {
      if (disposed || failed) return;
      for (const entry of entries) {
        const box = entry.borderBoxSize?.[0] || entry.borderBoxSize;
        rememberLabelSize(entry.target, {
          width: box?.inlineSize ?? entry.target.offsetWidth,
          height: box?.blockSize ?? entry.target.offsetHeight,
        });
      }
      schedule();
    });
    const observedLayout = new Set();
    const layoutObserver = new ResizeObserver(() => {
      layoutDirty = true;
      schedule();
    });
    const layoutMutations = new MutationObserver(() => {
      layoutDirty = true;
      schedule();
    });
    if (holder.parentElement)
      layoutMutations.observe(holder.parentElement, {
        childList: true,
        subtree: true,
      });
    function measureSceneLayout() {
      if (!layoutDirty) return;
      layoutDirty = false;
      const origin = holder.getBoundingClientRect();
      const selectors = [
        ".experience-header",
        ".atlas-heading",
        ".atlas-info",
        ".atlas-list-button",
        ".scene-dock",
        ".atlas-detail",
        ".coordinate-label",
      ];
      const liveLayout = new Set();
      const boxes = new Map();
      for (const selector of selectors) {
        const element = document.querySelector(selector);
        if (!element) continue;
        liveLayout.add(element);
        const rect = element.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) continue;
        boxes.set(selector, {
          left: rect.left - origin.left,
          right: rect.right - origin.left,
          top: rect.top - origin.top,
          bottom: rect.bottom - origin.top,
        });
      }
      for (const element of observedLayout) {
        if (liveLayout.has(element)) continue;
        layoutObserver.unobserve(element);
        observedLayout.delete(element);
      }
      for (const element of liveLayout) {
        if (observedLayout.has(element)) continue;
        observedLayout.add(element);
        layoutObserver.observe(element);
      }
      const scrollableScene = height > window.innerHeight + 1;
      const header = boxes.get(".experience-header");
      labelBounds = {
        left: 12,
        right: width - 12,
        top: Math.max(
          12,
          (scrollableScene
            ? header
              ? header.bottom - header.top
              : 4
            : (header?.bottom ?? 4)) + 8,
        ),
        bottom: scrollableScene
          ? height - 100
          : Math.min(
              height - 12,
              (boxes.get(".scene-dock")?.top ?? height) - 12,
            ),
      };
      labelObstacles = selectors
        .filter(
          (selector) =>
            selector !== ".experience-header" && selector !== ".scene-dock",
        )
        .map((selector) => boxes.get(selector))
        .filter(Boolean);
      const signature = JSON.stringify([labelBounds, labelObstacles]);
      if (signature !== layoutSignature) {
        layoutSignature = signature;
        labelLayoutVersion++;
      }
    }
    function measureNewLabels() {
      const liveLabels = new Set(
        [
          ...labels.current,
          resultLabel.current,
          ...runnerLabels.current.values(),
        ].filter((label) => label?.isConnected),
      );
      for (const label of observedLabels) {
        if (liveLabels.has(label)) continue;
        labelObserver.unobserve(label);
        observedLabels.delete(label);
      }
      // Read new labels together, before any position writes. Subsequent size
      // changes (fonts, breakpoints, focus text) arrive through ResizeObserver.
      for (const label of liveLabels) {
        if (observedLabels.has(label)) continue;
        rememberLabelSize(label, {
          width: label.offsetWidth,
          height: label.offsetHeight,
        });
        observedLabels.add(label);
        labelObserver.observe(label);
      }
    }
    function retireUnusedSheets(wallClock) {
      lastRelease = wallClock;
      sheetCacheDirty = false;
      const pinned = new Set();
      nodes.forEach((node) => {
        if (node.pendingHigh) pinned.add(node.pendingHigh);
        if (
          node.high &&
          node.group.visible &&
          node.dot.material.uniforms.uHighMix.value > 0
        )
          pinned.add(node.high);
      });
      const retired = sheetEvictions([...sheets.values()], {
        now: wallClock,
        pinned,
      });
      retired.forEach((entry) => {
        nodes.forEach((node) => {
          if (node.high !== entry) return;
          node.high = null;
          node.highMix = 0;
          node.dot.material.uniforms.uHigh.value = emptySheet;
          node.dot.material.uniforms.uHighMix.value = 0;
        });
        releaseSheet(entry);
        sheets.delete(entry.key);
      });
      if (import.meta.env.DEV)
        renderer.domElement.dataset.artworkCache = JSON.stringify(
          [...sheets.values()]
            .filter((entry) => entry.size !== "sm")
            .map((entry) => ({
              key: entry.key,
              bytes: entry.bytes,
              uploaded: entry.uploaded,
            })),
        );
    }
    let lensActiveUntil = 0;
    const move = (event) => {
      lensActiveUntil =
        event.target === renderer.domElement ? performance.now() + 850 : 0;
      // Workspace pointer activity must not wake its settled 3D backdrop.
      if (current.current.workspaceOpen) return;
      pointer.set(
        (event.clientX / width - 0.5) * 2,
        (event.clientY / height - 0.5) * 2,
      );
      if (current.current.motion)
        pointerStrength = Math.min(
          0.9,
          pointerStrength + pointer.distanceTo(pointerLast) * 1.5,
        );
      pointerLast.copy(pointer);
      if (dragging) {
        dragTarget.x += (event.clientX - previousX) * 0.006;
        dragTarget.y += (event.clientY - previousY) * 0.003;
        previousX = event.clientX;
        previousY = event.clientY;
      }
      if (current.current.motion) schedule();
    };
    const down = (event) => {
      if (
        event.button !== 0 ||
        !current.current.motion ||
        current.current.workspaceOpen
      )
        return;
      dragging = true;
      previousX = event.clientX;
      previousY = event.clientY;
      renderer.domElement.classList.add("dragging");
      renderer.domElement.setPointerCapture?.(event.pointerId);
    };
    const up = () => {
      dragging = false;
      renderer.domElement.classList.remove("dragging");
    };
    const visibility = () => {
      if (document.hidden) {
        cancelAnimationFrame(frame);
        frame = 0;
        last = 0;
      } else schedule();
    };
    function pixelToWorld(px, py, z, atZ = 8.6) {
      const viewHeight =
        2 * (atZ - z) * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
      return tmp.set(
        (px / width - 0.5) * viewHeight * camera.aspect,
        (0.5 - py / height) * viewHeight,
        z,
      );
    }
    // Compile every shader the scene will use, and draw everything once,
    // before anything moves. Otherwise each first appearance (the rays, the
    // team objects, the glass turning transparent) froze a frame mid-motion.
    function warmUp() {
      warmed = true;
      last = 0;
      // Issue moons are only created when a team is focused; stand-ins make
      // sure their two materials compile now rather than mid-zoom.
      const probes = [moonMaterial, activeMoonMaterial].map((material) =>
        satellites.add(new THREE.Mesh(moonGeometry, material)).children.at(-1),
      );
      renderer.setRenderTarget(composer ? composer.readBuffer : null);
      renderer.compile(scene, camera);
      introMaterial = false;
      silver.needsUpdate = true;
      silver.transmission = 0.5;
      renderer.compile(scene, camera);
      silver.side = THREE.BackSide;
      renderer.compile(scene, camera);
      silver.side = THREE.DoubleSide;
      silver.transmission = 0;
      silver.needsUpdate = true;
      renderer.compile(scene, camera);
      introMaterial = true;
      silver.needsUpdate = true;
      renderer.setRenderTarget(null);
      const hidden = [];
      scene.traverse((object) => {
        if (!object.visible) {
          hidden.push(object);
          object.visible = true;
        }
      });
      try {
        if (composer) composer.render();
        else renderer.render(scene, camera);
      } finally {
        hidden.forEach((object) => (object.visible = false));
        probes.forEach((probe) => satellites.remove(probe));
      }
    }
    function animate(now) {
      frame = 0;
      if (disposed || failed || document.hidden) return;
      const started = performance.now(),
        wallClock = started / 1000,
        s = current.current,
        mobile = width < 700,
        moving = s.motion;
      const delta = last ? Math.min((now - last) / 1000, 0.05) : 1 / 60;
      last = now;
      // Heavy one-off work (baking the space environment, compiling every
      // shader) happens before the intro starts or after it has finished,
      // never in the middle of the particles assembling.
      if (
        environmentBuffer &&
        (introTime === 0 || introTime > 3.4 || s.phase !== "arrival")
      )
        applyEnvironment();
      const holdIntro =
        !warmed || (!environmentSettled && started - mountedAt < 1500);
      if (moving) {
        elapsed += delta;
        if (!holdIntro) introTime += delta;
      }
      if (lastPhase !== s.phase) {
        lastPhase = s.phase;
        layoutDirty = true;
        transitionFrames = 120;
        phaseAge = 0;
      } else phaseAge += delta;
      const blend = moving ? 1 - Math.exp(-3.6 * delta) : 1,
        gentle = moving ? 1 - Math.exp(-2.8 * delta) : 1;
      const atlas = s.phase === "atlas",
        result = s.phase === "result",
        processing = s.phase === "processing",
        compose = s.phase === "compose";
      if (activitySource !== s.activity) {
        activitySource = s.activity;
        activityMap = new Map((s.activity?.teams || []).map((t) => [t.id, t]));
        activityMaximum = Math.max(
          0,
          ...(s.activity?.teams || []).map((t) => t.count),
        );
      }
      measureNewLabels();
      if (atlas) measureSceneLayout();
      const selectedIndex = s.teams.findIndex((t) => t.id === s.selectedTeam);
      const focusing = atlas && selectedIndex >= 0;
      const validResult = result && selectedIndex >= 0;
      if (validResult && s.resultKey && !seenResults.current.has(s.resultKey)) {
        seenResults.current.add(s.resultKey);
        burstAge = moving ? 0 : Infinity;
      } else if (!validResult || !moving) burstAge = Infinity;
      if (validResult && moving && Number.isFinite(burstAge)) burstAge += delta;
      if (lastSelectedTeam !== s.selectedTeam) {
        lastSelectedTeam = s.selectedTeam;
        layoutDirty = true;
        moonOrbitPhase = 0;
      }
      const activeIssue = s.issues.find(
        (issue) =>
          issue.id === s.activeIssueId && issue.team_id === s.selectedTeam,
      );
      if (moving && !activeIssue) moonOrbitPhase += delta * 0.08;
      // Result choreography (seconds since the answer arrived). Without motion,
      // or when revisiting a case, every value is already at its final state.
      const revealTime = Number.isFinite(burstAge) ? burstAge : 99;
      const after = (a, b) => THREE.MathUtils.smoothstep(revealTime, a, b);
      const entering = after(0, 0.55),
        decided = after(1.15, 2.05),
        promoted = after(1.25, 2.4);
      const flare =
        validResult && revealTime < 1.25
          ? Math.sin(
              THREE.MathUtils.clamp((revealTime - 0.35) / 0.9, 0, 1) * Math.PI,
            )
          : 0;
      arrivalPulse.uArrivalPulse.value = moving ? flare * 2 : 0;
      arrivalPulse.uPulseRadius.value =
        THREE.MathUtils.clamp((revealTime - 0.35) / 0.6, 0, 1) * 1.7;
      if (lastAlternatives !== s.resultAlternatives) {
        lastAlternatives = s.resultAlternatives;
        alternatives = new Map(
          (s.resultAlternatives || []).map((a) => [
            a.team_id,
            THREE.MathUtils.clamp(Number(a.confidence) || 0, 0, 1),
          ]),
        );
      }
      const reviewing = Boolean(s.resultNeedsReview);
      const winnerIndex = validResult && !reviewing ? selectedIndex : -1;
      const topShare = Math.max(0.0001, ...alternatives.values());
      const compact = width < 1100;
      if (result) {
        if (mobile) {
          // Phones reserve a band above the answer (like the home artwork).
          const band = document
            .querySelector(".result-artwork-band")
            ?.getBoundingClientRect();
          const top = band && band.height > 0 ? band.top : height * 0.1,
            tall = band && band.height > 0 ? band.height : height * 0.26;
          knotHome.copy(pixelToWorld(width * 0.27, top + tall * 0.5, 0, 8));
          heroHome.copy(pixelToWorld(width * 0.76, top + tall * 0.34, 0.7, 8));
        } else {
          // The answer is the centrepiece: the chosen object comes forward
          // out of the glass and settles in front of it, so the sculpture's
          // rings frame it instead of competing with it.
          const centre = width * (compact ? 0.7 : 0.64);
          knotHome.copy(pixelToWorld(centre, height * 0.47, 0, 7.4));
          heroHome.copy(pixelToWorld(centre, height * 0.5, 1.6, 7.4));
        }
      }
      const fanSize = mobile ? 0.5 : compact ? 0.78 : 1;
      // Once settled on a phone, the prism tracks its band exactly on scroll.
      const pinned = mobile && result && (phaseAge > 2.4 || !moving);
      const draft = THREE.MathUtils.clamp(Number(s.draftSignal) || 0, 0, 1);
      if (lastIssues !== s.issues) {
        lastIssues = s.issues;
        nodes.forEach((node, i) => {
          node.moons.clear();
          node.issueIds = s.issues
            .filter((issue) => issue.team_id === s.teams[i]?.id)
            .map((issue) => issue.id);
          node.issueIds.forEach(() =>
            node.moons.add(new THREE.Mesh(moonGeometry, moonMaterial)),
          );
        });
      }
      // Base atlas coordinates are genuinely 3D, framed to clear the heading
      // and footer. The camera flies to a stable world target on selection.
      nodes.forEach((node, i) => {
        const a = (i / 11) * Math.PI * 2 - Math.PI / 2;
        if (mobile) {
          const row = Math.floor(i / 2);
          const x = width * (i === 10 ? 0.5 : i % 2 ? 0.75 : 0.25);
          const y = 380 + row * 170;
          nodeDestinations[i].copy(pixelToWorld(x, y, 0));
        } else {
          // Keep the bottom caption row above the dock on shorter desktops,
          // without reducing any of the artwork's scale or rendering quality.
          const shortDisplay = THREE.MathUtils.clamp(
            (820 - height) / 100,
            0,
            1,
          );
          const x = width * (0.5 + Math.cos(a) * 0.33),
            y =
              height *
              (0.565 -
                shortDisplay * 0.045 +
                Math.sin(a) * (0.225 - shortDisplay * 0.035));
          nodeDestinations[i].copy(pixelToWorld(x, y, Math.sin(i * 2.1) * 0.7));
        }
        if (validResult) {
          const steady = i === winnerIndex || i === selectedIndex;
          fanSlot(
            nodeDestinations[i],
            i,
            knotHome,
            fanSize,
            steady || !moving ? 0 : Math.sin(elapsed * 0.16 + i * 0.9) * 0.14,
          );
          if (mobile)
            nodeDestinations[i].y =
              knotHome.y + (nodeDestinations[i].y - knotHome.y) * 0.7 + 0.1;
          if (i === winnerIndex) nodeDestinations[i].lerp(heroHome, promoted);
          else if (reviewing && i === selectedIndex)
            nodeDestinations[i].lerp(heroHome, promoted);
        }
        node.group.position.lerp(nodeDestinations[i], pinned ? 1 : blend);
      });
      if (focusing) {
        const destination = nodeDestinations[selectedIndex],
          distance = mobile ? 5.6 : 5.5;
        const viewHeight =
          2 * distance * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
        const desiredX = mobile ? 0.5 : ((width - 340) * 0.5) / width,
          desiredY = mobile ? 0.375 : 0.51;
        cameraTarget.set(
          destination.x + (0.5 - desiredX) * viewHeight * camera.aspect,
          destination.y - (0.5 - desiredY) * viewHeight,
          destination.z + distance,
        );
      } else if (validResult) {
        // Push in while the light enters the glass, then pull back to reveal
        // the fan; afterwards a slow drift keeps the layers moving apart.
        const push = revealTime < 0.95 ? 1 : 0;
        cameraTarget.set(
          moving ? Math.sin(elapsed * 0.13) * 0.16 + pointer.x * 0.16 : 0,
          moving ? Math.cos(elapsed * 0.1) * 0.08 - pointer.y * 0.1 : 0,
          (mobile ? 8 : 7.4) - push * (mobile ? 0.45 : 0.85),
        );
      } else
        cameraTarget.set(0, 0, mobile ? (atlas ? 8.6 : 8) : atlas ? 8.6 : 7.1);
      if (s.workspaceOpen && !mobile) {
        cameraTarget.z += 1.05;
        cameraTarget.x -= 0.2;
      }
      if (compose && !mobile && !s.workspaceOpen) {
        cameraTarget.x = 0.18;
        cameraTarget.y = 0.08;
        cameraTarget.z = 7.5;
      }
      // Choose caption sides in the final camera pose, once per layout. During
      // travel only project their own object; live counts never re-run placement.
      const planKey = `${width}:${height}:${s.selectedTeam}:${labelLayoutVersion}`;
      if (atlas && !s.workspaceOpen && planKey !== atlasPlanKey) {
        labelCamera.copy(camera);
        labelCamera.position.copy(cameraTarget);
        labelCamera.rotation.set(0, 0, 0);
        labelCamera.updateMatrixWorld();
        const scale = mobile
          ? 0.75 * Math.min(1, window.innerHeight / height)
          : compact
            ? 0.88
            : 1;
        const items = nodes.map((node, i) => {
          const destination = nodeDestinations[i];
          projected.copy(destination).project(labelCamera);
          const x = (projected.x * 0.5 + 0.5) * width;
          const y = (-projected.y * 0.5 + 0.5) * height;
          const pixelsPerUnit =
            height /
            (2 *
              Math.max(0.5, cameraTarget.z - destination.z) *
              Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
          // Reserve the largest volume scale so an arriving snapshot only changes
          // the artwork's glow/size, never the caption's assigned place.
          const finalScale =
            scale *
            (focusing
              ? i === selectedIndex
                ? mobile
                  ? 0.5
                  : 1.8
                : 0.6
              : (mobile ? 1 : 1.4) * 1.13);
          const halfCrystal = OBJECT_HALF * finalScale * pixelsPerUnit;
          const measured = labelMeasurements.get(labels.current[i]);
          const labelWidth = measured?.width || (mobile ? 150 : 230);
          const labelHeight = measured?.height || (mobile ? 44 : 58);
          const halfLabel = labelHeight / 2;
          let offsetX = 0,
            offsetY;
          if (focusing) {
            const radius = mobile
              ? 0.15 + Math.min(node.issueIds.length, 16) * 0.003
              : 0.54 + Math.min(node.issueIds.length, 16) * 0.012;
            offsetY = radius * pixelsPerUnit * 0.82 + halfLabel + 14;
          } else if (mobile) offsetY = halfCrystal + halfLabel + 12;
          else {
            const angle = (i / 11) * Math.PI * 2 - Math.PI / 2;
            const dx = Math.cos(angle),
              dy = Math.sin(angle);
            const reach = Math.min(
              Math.abs(dx) > 0.001
                ? (labelWidth / 2 + halfCrystal + 10) / Math.abs(dx)
                : Infinity,
              Math.abs(dy) > 0.001
                ? (halfLabel + halfCrystal + 10) / Math.abs(dy)
                : Infinity,
            );
            offsetX = dx * reach;
            offsetY = dy * reach;
          }
          return {
            x,
            y,
            offsetX,
            offsetY,
            labelWidth,
            labelHeight,
            crystalHalfWidth: halfCrystal,
            crystalHalfHeight: halfCrystal,
            visible:
              !(mobile && focusing) && (!focusing || i === selectedIndex),
          };
        });
        atlasLabelPlan =
          mobile && !focusing
            ? items.map((item) => ({ x: 0, y: item.offsetY }))
            : planAtlasLabels(items, labelBounds, labelObstacles);
        atlasPlanKey = planKey;
      }
      const journeySignature = `${s.phase}:${s.selectedTeam}:${s.workspaceOpen}:${s.journeyKey}`;
      if (cameraJourney !== journeySignature) {
        cameraJourney = journeySignature;
        journeyAge = 0;
        journeyStart.copy(camera.position);
        arrivalNotified = false;
      }
      journeyAge += delta;
      const travel = moving ? Math.min(1, journeyAge / JOURNEY_SECONDS) : 1;
      if (travel < 1) {
        const t = smoothJourney(travel);
        camera.position.lerpVectors(journeyStart, cameraTarget, t);
        // A shallow dolly arc keeps the subject framed while depth changes.
        camera.position.z += Math.sin(Math.PI * t) * 0.25;
      } else camera.position.lerp(cameraTarget, blend);
      if (!arrivalNotified && travel >= 0.55) {
        arrivalNotified = true;
        current.current.onTravelReady?.(s.journeyKey);
      }
      if (import.meta.env.DEV) {
        renderer.domElement.dataset.camera = camera.position
          .toArray()
          .map((n) => n.toFixed(3))
          .join(",");
        renderer.domElement.dataset.journey = String(travel);
      }

      camera.rotation.set(0, 0, 0);
      camera.updateMatrixWorld();
      artworkTarget.set(
        mobile
          ? atlas
            ? 0
            : compose || result
              ? 0.44
              : 0.38
          : atlas
            ? 0
            : result
              ? 1.35
              : compose
                ? 1.75
                : 1.15,
        mobile
          ? atlas
            ? -0.2
            : compose || result
              ? 1.4
              : processing
                ? -0.3
                : -0.7
          : 0,
        0,
      );
      if (result) artworkTarget.copy(knotHome);
      // In the atlas the glass sits at the ring's centre, inside the ring.
      else if (atlas && !mobile)
        artworkTarget.copy(pixelToWorld(width * 0.5, height * 0.565, 0, 8.6));
      if (s.workspaceOpen && !mobile) {
        artworkTarget.x = 2.25;
        artworkTarget.y = 0.1;
      }
      let homeArtSize = null;
      if (mobile && s.phase === "arrival") {
        const band = document.querySelector(".home-artwork-band");
        const rect = band?.getBoundingClientRect();
        if (rect && rect.height > 0) {
          artworkTarget.copy(
            pixelToWorld(
              rect.left + rect.width / 2,
              rect.top + rect.height / 2,
              0,
              8,
            ),
          );
          const viewHeight =
            16 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
          homeArtSize =
            (Math.min(190, rect.height - 20) * viewHeight) / (height * 4.2);
        }
      }
      artwork.position.lerp(
        artworkTarget,
        (mobile && s.phase === "arrival") || pinned ? 1 : blend,
      );
      const scale =
        homeArtSize ??
        (mobile
          ? atlas
            ? 0.34
            : result
              ? 0.27
              : compose
                ? 0.31
                : processing
                  ? 0.58
                  : 0.5
          : atlas
            ? 0.36
            : result
              ? // Opens up as the answer arrives so the rings encircle it.
                (compact ? 0.46 : 0.56) * (1 + promoted * 0.25)
              : compose
                ? 0.93
                : 1);
      artwork.scale.lerp(tmp.setScalar(scale), blend);
      if (moving) {
        rotation.x += (dragTarget.x + pointer.x * 0.12 - rotation.x) * 0.045;
        rotation.y += (dragTarget.y + pointer.y * 0.08 - rotation.y) * 0.045;
      }
      angularSpeed = THREE.MathUtils.lerp(
        angularSpeed,
        processing ? 0.32 : result ? 0.05 + flare * 0.5 : 0.065,
        gentle,
      );
      if (moving) {
        spin += delta * angularSpeed;
        haloSpin += delta * angularSpeed * 0.4;
      }
      sculpture.rotation.set(
        0.3 + rotation.y + (moving ? Math.sin(elapsed * 0.19) * 0.07 : 0),
        -0.45 + rotation.x + spin,
        -0.4,
      );
      halo.rotation.set(0, rotation.x * 0.3, haloSpin);
      const glass = compose ? draft : processing || result ? 1 : 0;
      silver.metalness = THREE.MathUtils.lerp(
        silver.metalness,
        0.96 - glass * 0.96,
        gentle,
      );
      // Any transmission at all makes three redraw the whole scene into a
      // full-resolution, mipmapped buffer (twice, for double-sided glass)
      // every frame. The resting 2% is invisible, so the pass only runs once
      // the sculpture actually turns to glass. Both shader variants are
      // compiled up front (see warmUp), so the switch costs nothing.
      transmissionLevel = THREE.MathUtils.lerp(
        transmissionLevel,
        0.02 + glass * 0.96,
        gentle,
      );
      silver.transmission = transmissionLevel > 0.03 ? transmissionLevel : 0;
      silver.roughness = THREE.MathUtils.lerp(
        silver.roughness,
        0.11 - glass * 0.085,
        gentle,
      );
      silver.iridescence = THREE.MathUtils.lerp(
        silver.iridescence,
        0.08 + glass * 0.52,
        gentle,
      );
      silver.envMapIntensity = THREE.MathUtils.lerp(
        silver.envMapIntensity,
        1.35 - glass * 0.35,
        gentle,
      );
      arrivalPulse.uGlassGlow.value = THREE.MathUtils.lerp(
        arrivalPulse.uGlassGlow.value,
        glass * (result ? 0.55 + flare * 0.8 : processing ? 0.6 : 0.3),
        gentle,
      );
      coreLight.intensity = THREE.MathUtils.lerp(
        coreLight.intensity,
        result ? 5 + flare * 34 : processing ? 9 : compose ? draft * 3 : 0,
        validResult && flare > 0 ? blend : gentle,
      );
      ribbons.forEach((r, i) => {
        const a = (i / 3) * Math.PI * 2,
          separation = atlas ? 0.85 : compose ? (1 - draft) * 0.4 : 0;
        r.position.lerp(
          tmp.set(Math.cos(a) * separation, Math.sin(a) * separation, 0),
          blend,
        );
      });
      artwork.visible = (!focusing || s.workspaceOpen) && !(atlas && mobile);
      artwork.updateMatrixWorld(true);
      sculpture.updateMatrixWorld(true);
      particleMaterial.uniforms.uTargetMatrix.value.copy(sculpture.matrixWorld);
      const opening = moving && s.phase === "arrival" && introTime < 3.2;
      const intro = opening
        ? Math.min(1, introTime / 1.6) *
          (1 - THREE.MathUtils.smoothstep(introTime, 2.2, 3.2))
        : 0;
      if (introMaterial && !opening) {
        introMaterial = false;
        silver.needsUpdate = true;
      }
      arrivalPulse.uMaterialize.value = opening
        ? THREE.MathUtils.smoothstep(introTime, 0.9, 2.3)
        : 1;
      const assembly = compose
        ? draft
        : processing || result
          ? 1
          : atlas
            ? 0.05
            : progressValue < 100
              ? 0.15 + (0.85 * progressValue) / 100
              : intro;
      particleMaterial.uniforms.uAssembly.value = THREE.MathUtils.lerp(
        particleMaterial.uniforms.uAssembly.value,
        assembly,
        gentle,
      );
      const opacity = result
        ? 0.035
        : compose
          ? 0.18 + draft * 0.2
          : processing
            ? 0.32
            : atlas
              ? 0.13
              : 0.23;
      particleMaterial.uniforms.uOpacity.value = THREE.MathUtils.lerp(
        particleMaterial.uniforms.uOpacity.value,
        focusing ? 0.045 : opacity,
        gentle,
      );
      driftVelocity = THREE.MathUtils.lerp(
        driftVelocity,
        result ? 0 : compose ? 0.0015 : 0.006,
        gentle,
      );
      if (moving) drift += delta * driftVelocity;
      pointerStrength = THREE.MathUtils.lerp(
        pointerStrength,
        0,
        1 - Math.exp(-3 * delta),
      );
      particleMaterial.uniforms.uTime.value = elapsed;
      particleMaterial.uniforms.uDrift.value = drift;
      particleMaterial.uniforms.uPointerStrength.value = moving
        ? pointerStrength
        : 0;
      const viewHeight =
        2 *
        camera.position.z *
        Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
      particleMaterial.uniforms.uPointer.value.set(
        camera.position.x + pointer.x * viewHeight * camera.aspect * 0.5,
        camera.position.y - pointer.y * viewHeight * 0.5,
        0,
      );
      aura.material.opacity = THREE.MathUtils.lerp(
        aura.material.opacity,
        processing ? 0.28 : result ? 0.12 : 0.17,
        gentle,
      );
      // The glow behind the glass follows it from the camera's point of view.
      const focusedGlass =
        focusing && nodes[selectedIndex].live?.userData.hasGlass;
      const glassSubject = focusedGlass
        ? nodes[selectedIndex].group.position
        : artwork.position;
      const behind =
        (camera.position.z + 9) /
        Math.max(0.5, camera.position.z - glassSubject.z);
      backdropMaterial.uniforms.uCenter.value.set(
        camera.position.x + (glassSubject.x - camera.position.x) * behind,
        camera.position.y + (glassSubject.y - camera.position.y) * behind,
      );
      backdropStrength = THREE.MathUtils.lerp(
        backdropStrength,
        focusing
          ? focusedGlass
            ? 0.15
            : 0.015
          : atlas
            ? 0.03
            : result
              ? 0.26 + flare * 0.55
              : processing
                ? 0.3
                : compose
                  ? 0.04 + draft * 0.16
                  : 0.045,
        validResult && flare > 0 ? blend : gentle,
      );
      backdropMaterial.uniforms.uStrength.value = backdropStrength;
      backdropMaterial.uniforms.uRadius.value =
        Math.max(0.3, artwork.scale.x) * 3.2 * behind;
      resultPresence = moving
        ? THREE.MathUtils.lerp(
            resultPresence,
            validResult ? 1 : 0,
            validResult ? gentle : 1 - Math.exp(-6 * delta),
          )
        : validResult
          ? 1
          : 0;
      if (selectedIndex >= 0 && (atlas || validResult))
        requestMesh(nodes[selectedIndex], s.selectedTeam);
      const rayColors = rayUniforms.uColor.value;
      const objectScale = mobile
        ? 0.75 * Math.min(1, window.innerHeight / height)
        : compact
          ? 0.88
          : 1;
      const warmArtwork = s.phase !== "arrival" || !moving || introTime > 3.4;

      satellites.visible = true;
      // Every destination's on-screen footprint, so no caption settles on
      // top of a neighbour and reads as that neighbour's name.
      const objectBoxes =
        focusing && !mobile
          ? nodes.map((node) => {
              node.group.getWorldPosition(projected).project(camera);
              const cx = (projected.x * 0.5 + 0.5) * width,
                cy = (-projected.y * 0.5 + 0.5) * height;
              const half =
                (OBJECT_HALF * node.dot.scale.x * height) /
                (2 *
                  Math.max(0.5, camera.position.z - node.group.position.z) *
                  Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
              return {
                left: cx - half,
                right: cx + half,
                top: cy - half,
                bottom: cy + half,
              };
            })
          : [];
      nodes.forEach((node, i) => {
        const active = i === selectedIndex,
          winner = i === winnerIndex,
          teamId = s.teams[i]?.id,
          ranked = teamId !== undefined && alternatives.has(teamId),
          share = ranked ? alternatives.get(teamId) : 0;
        // Once the answer is decided, only it and the model's ranked
        // runners-up stay; the other teams fade out of the result.
        const inResult =
          i === winnerIndex || i === selectedIndex || ranked || decided < 0.5;
        // A focused destination keeps its distant neighbours as context, but
        // any close enough to crowd it (or slip under its caption) bows out.
        const crowding =
          focusing &&
          !active &&
          objectBoxes.length > 0 &&
          Math.hypot(
            (objectBoxes[i].left + objectBoxes[i].right) / 2 -
              (objectBoxes[selectedIndex].left +
                objectBoxes[selectedIndex].right) /
                2,
            (objectBoxes[i].top + objectBoxes[i].bottom) / 2 -
              (objectBoxes[selectedIndex].top +
                objectBoxes[selectedIndex].bottom) /
                2,
          ) <
            Math.min(width, height) * 0.3;
        const present = atlas
          ? (!focusing || !mobile || active) && !crowding
          : validResult && inResult;
        node.presence = moving
          ? THREE.MathUtils.lerp(
              node.presence,
              present ? 1 : 0,
              present ? gentle : blend,
            )
          : present
            ? 1
            : 0;
        node.group.visible = node.presence > 0.01;
        node.group.scale.setScalar(Math.max(node.presence, 0.001));
        if (validResult) {
          // Before the split every ray carries the same light; afterwards
          // only the model's ranked alternatives keep any of it.
          const settled = winner
            ? 1
            : ranked
              ? reviewing
                ? 0.3 + 0.7 * Math.sqrt(share / topShare)
                : 0.1 + 0.8 * Math.sqrt(share)
              : 0;
          const reach = after(0.45 + i * 0.035, 1.05 + i * 0.035);
          rayUniforms.uReach.value[i] = reach;
          rayTargetPower[i] =
            THREE.MathUtils.lerp(0.55, settled, decided) *
            (0.35 + 0.65 * reach);
          rayUniforms.uWidth.value[i] = winner
            ? 0.011 + 0.021 * decided
            : ranked
              ? 0.011 + 0.004 * decided
              : 0.0095;
          rayUniforms.uFlow.value[i] = winner ? decided : 0;
          rayColors[i].setHex(SPECTRUM[i]);
          if (winner) rayColors[i].lerp(white, 0.4 * decided);
          else if (reviewing && ranked) rayColors[i].lerp(amber, decided);
        }
        const lit = rayTargetPower[i] * resultPresence;
        rayUniforms.uPower.value[i] = lit;
        const chosenHere = winner || (validResult && reviewing && active);
        const resultScale = winner
          ? 1.05 + promoted * (mobile ? 0.45 : 1.85)
          : reviewing && active
            ? 1.05 + promoted * (mobile ? 0.3 : 1.5)
            : 0.62 + 0.55 * Math.min(1, rayTargetPower[i] * 1.4);
        const focusScale =
          focusing && active
            ? mobile
              ? 0.5
              : 1.8
            : validResult
              ? resultScale
              : // The overview ring shows the objects large enough to read;
                // once one is focused, its neighbours step back so none
                // drifts between it and its caption.
                atlas && !mobile
                ? focusing
                  ? 0.6
                  : 1.4
                : 1;
        const counts = activityMap.get(teamId);
        const volume = atlasActivity(
          counts?.count || 0,
          counts?.pending || 0,
          activityMaximum,
        );
        node.dot.scale.lerp(
          tmp.setScalar(
            focusScale * objectScale * (atlas && !focusing ? volume.scale : 1),
          ),
          blend,
        );
        const u = node.dot.material.uniforms;
        if (teamId && node.teamId !== teamId) {
          node.teamId = teamId;
          node.low = null;
          node.high = null;
          node.pendingHigh = null;
          node.highMix = 0;
          u.uHigh.value = emptySheet;
        }
        if (present && warmArtwork && (atlas || chosenHere || ranked))
          requestMesh(node, teamId);
        if (
          !node.low &&
          warmArtwork &&
          present &&
          node.meshState === "fallback"
        )
          node.low = sheet(teamId, "sm");
        if (node.low?.uploaded && u.uLow.value !== node.low.texture)
          u.uLow.value = node.low.texture;
        // Close-ups switch to the large sheet (same frames, four times the
        // pixels) once it is uploaded. Uploading it takes several frames'
        // worth of time, so it waits until the reveal or the zoom is over and
        // the object is only swaying; the switch itself is a crossfade.
        const closeUp =
          node.meshState === "fallback" &&
          node.teamId &&
          (chosenHere || (focusing && active && !mobile)) &&
          node.presence > 0.5;
        if (!closeUp) {
          node.closeSince = 0;
          node.pendingHigh = null;
        } else if (!node.closeSince) node.closeSince = wallClock;
        if (closeUp) {
          const nextHigh = sheet(node.teamId, mobile ? "md" : "lg");
          if (!nextHigh) return;
          node.pendingHigh = nextHigh;
          nextHigh.lastUsed = wallClock;
          const settled = validResult
            ? revealTime > 2.5
            : wallClock - node.closeSince > 1.4;
          if (nextHigh.texture && !nextHigh.uploaded && (settled || !moving)) {
            uploadSheet(nextHigh);
          }
          // Keep the existing artwork visible while a resized window loads
          // its appropriate close-up. Both sheets have identical frames.
          if (nextHigh.uploaded) node.high = nextHigh;
        }
        const artworkReady = Boolean(node.live || node.low?.uploaded);
        node.artworkOpacity = moving
          ? THREE.MathUtils.lerp(
              node.artworkOpacity,
              artworkReady ? 1 : 0,
              gentle,
            )
          : artworkReady
            ? 1
            : 0;
        node.dot.visible = !node.live && Boolean(node.low?.uploaded);
        if (node.live) {
          node.live.visible = node.group.visible;
          node.live.position.copy(node.dot.position);
          node.live.scale.setScalar(OBJECT_HALF * node.dot.scale.x);
          node.live.rotation.set(
            moving
              ? Math.sin(elapsed * 0.15 + node.phase) * 0.08 +
                  (active ? rotation.y * 0.35 : 0)
              : 0,
            moving
              ? Math.sin(elapsed * 0.24 + node.phase) * 0.27 +
                  (active ? rotation.x * 0.6 + pointer.x * 0.12 : 0)
              : 0,
            node.dot.rotation.z,
          );
        }
        const highReady = Boolean(closeUp && node.high?.uploaded);
        if (highReady) u.uHigh.value = node.high.texture;
        node.highMix = moving
          ? THREE.MathUtils.lerp(node.highMix, highReady ? 1 : 0, gentle)
          : highReady
            ? 1
            : 0;
        u.uHighMix.value = node.highMix > 0.003 ? node.highMix : 0;
        // The turntable frame: a slow sway plus the angle the camera sees the
        // object from, so parallax turns it the way a real object would.
        const swayAmount = chosenHere || (focusing && active) ? 15 : 10;
        const sway = moving
          ? Math.sin(elapsed * 0.24 + node.phase) * swayAmount
          : 0;
        const view = THREE.MathUtils.radToDeg(
          Math.atan2(
            node.group.position.x - camera.position.x,
            Math.max(0.5, camera.position.z - node.group.position.z),
          ),
        );
        const yaw = THREE.MathUtils.clamp(
          sway + view * 0.7,
          -OBJECT_SWEEP,
          OBJECT_SWEEP,
        );
        node.frame =
          ((yaw + OBJECT_SWEEP) / (2 * OBJECT_SWEEP)) * (OBJECT_FRAMES - 1);
        u.uFrame.value = node.frame;
        // A second, slower axis: the object tilts and floats as it turns.
        const lift = chosenHere || (focusing && active) ? 1 : 0.6;
        node.dot.rotation.z = moving
          ? Math.sin(elapsed * 0.17 + node.phase * 1.3) * 0.045 * lift
          : 0;
        node.dot.position.y = moving
          ? Math.sin(elapsed * 0.42 + node.phase) *
            0.018 *
            node.dot.scale.y *
            lift
          : 0;
        // Light: the ray reaching an object flashes it; afterwards only the
        // model's ranked teams stay fully lit.
        const hitAt = 1.05 + i * 0.035;
        const hit =
          validResult && revealTime < hitAt + 0.6
            ? Math.sin(
                THREE.MathUtils.clamp((revealTime - hitAt) / 0.6, 0, 1) *
                  Math.PI,
              ) * rayTargetPower[i]
            : 0;
        const brightness = validResult
          ? chosenHere
            ? 1
            : 0.48 + 0.52 * Math.min(1, rayTargetPower[i] * 1.6)
          : focusing
            ? active
              ? 1
              : 0.55
            : 0.94;
        node.bright = moving
          ? THREE.MathUtils.lerp(node.bright, brightness, gentle)
          : brightness;
        u.uBright.value = node.bright + hit * 0.3;
        if (node.live) node.live.userData.lightUniform.value = u.uBright.value;
        u.uOpacity.value =
          THREE.MathUtils.smoothstep(node.presence, 0, 0.6) *
          node.artworkOpacity;
        if (node.live) setTeamOpacity(node.live, u.uOpacity.value);
        if (validResult) u.uTint.value.copy(rayColors[i]);
        else u.uTint.value.setHex(0xc9bcff);
        u.uTintAmount.value =
          validResult && reviewing && (ranked || active) ? 0.22 : 0.06;
        if (validResult) tint.copy(rayColors[i]);
        else tint.setHex(active ? 0xae9aff : 0x8d7fd6);
        node.flare.material.color.lerp(tint, validResult ? 1 : gentle);
        node.flare.material.opacity = THREE.MathUtils.lerp(
          node.flare.material.opacity,
          validResult
            ? 0.035 + 0.2 * rayTargetPower[i] + 0.35 * hit
            : focusing
              ? active
                ? 0.32
                : 0.05
              : volume.glow,
          gentle,
        );
        node.flare.scale.setScalar(
          node.dot.scale.x * OBJECT_SIZE * (chosenHere ? 1.9 : 1.55),
        );
        node.moons.visible = focusing && active;
        node.orbit.visible = focusing && active;
        const moonCount = node.issueIds.length,
          radius =
            mobile && focusing
              ? 0.15 + Math.min(moonCount, 16) * 0.003
              : 0.54 + Math.min(moonCount, 16) * 0.012;
        node.orbit.scale.setScalar(radius);
        node.orbit.visible = focusing && active && !mobile;
        node.moons.children.forEach((moon, j) => {
          const a = (j / Math.max(moonCount, 1)) * Math.PI * 2 + moonOrbitPhase;
          const isActive = activeIssue?.id === node.issueIds[j];
          if (mobile && focusing && active) {
            const columns = Math.min(6, Math.ceil(moonCount / 2));
            const row = Math.floor(j / columns),
              column = j % columns;
            const itemsInRow = Math.min(columns, moonCount - row * columns);
            node.group.getWorldPosition(projected).project(camera);
            const centerX = (projected.x * 0.5 + 0.5) * width,
              centerY = (-projected.y * 0.5 + 0.5) * height;
            const px = centerX + (column - (itemsInRow - 1) / 2) * 48;
            const py = centerY + (row === 0 ? -36 : 36 + (row - 1) * 48);
            const worldHeight =
              2 *
              (camera.position.z - node.group.position.z) *
              Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
            moon.position.set(
              camera.position.x +
                (px / width - 0.5) * worldHeight * camera.aspect -
                node.group.position.x,
              camera.position.y +
                (0.5 - py / height) * worldHeight -
                node.group.position.y,
              0,
            );
          } else
            moon.position.set(
              Math.cos(a) * radius,
              Math.sin(a) * radius * 0.63,
              Math.sin(a) * radius * 0.6,
            );
          moon.material = isActive ? activeMoonMaterial : moonMaterial;
          moon.scale.lerp(tmp.setScalar(isActive ? 2.2 : 1), blend);
          const hit = moonLabels.current.get(node.issueIds[j]);
          if (hit && focusing && active) {
            moon.getWorldPosition(projected).project(camera);
            hit.style.left = `${(projected.x * 0.5 + 0.5) * width}px`;
            hit.style.top = `${(-projected.y * 0.5 + 0.5) * height}px`;
            hit.style.visibility = "visible";
          }
        });
        const label = labels.current[i];
        if (label && atlas) {
          node.group.getWorldPosition(projected).project(camera);
          const x = (projected.x * 0.5 + 0.5) * width,
            y = (-projected.y * 0.5 + 0.5) * height;
          const pixelsPerUnit =
            height /
            (2 *
              (camera.position.z - node.group.position.z) *
              Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
          const crystalW = OBJECT_HALF * node.dot.scale.x * pixelsPerUnit,
            crystalH = OBJECT_HALF * node.dot.scale.y * pixelsPerUnit;
          const measured = labelMeasurements.get(label);
          const halfLabel = (measured?.height || 44) / 2;
          const offset = atlasLabelPlan[i];
          const caption = { x: x + (offset?.x || 0), y: y + (offset?.y || 0) };
          label.style.left = `${caption.x}px`;
          label.style.top = `${caption.y}px`;
          // A hairline from the caption's edge to its own object, so the
          // pairing stays unmistakable wherever the caption had to move.
          if (!focusing && !mobile) {
            const dx = x - caption.x,
              dy = y - caption.y,
              angle = Math.atan2(dy, dx),
              halfW = (measured?.width || 150) / 2;
            const start = Math.min(
              Math.abs(Math.cos(angle)) > 0.001
                ? halfW / Math.abs(Math.cos(angle))
                : Infinity,
              Math.abs(Math.sin(angle)) > 0.001
                ? halfLabel / Math.abs(Math.sin(angle))
                : Infinity,
            );
            const end = Math.hypot(dx, dy) - Math.min(crystalW, crystalH) * 0.8;
            label.style.setProperty("--leader-start", `${start}px`);
            label.style.setProperty(
              "--leader-length",
              `${Math.max(0, end - start)}px`,
            );
            label.style.setProperty("--leader-angle", `${angle}rad`);
          } else label.style.setProperty("--leader-length", "0px");
          const show =
            Boolean(offset) &&
            !(mobile && focusing) &&
            (!focusing || active) &&
            x > 50 &&
            x < width - 50 &&
            y > (mobile ? 250 : height * 0.25) &&
            y < (mobile ? height - 100 : height * 0.84);
          label.style.visibility = show ? "visible" : "hidden";
          label.style.opacity = show ? "1" : "0";
        }
      });
      rays.visible = resultPresence > 0.003;
      stream.visible = rays.visible && selectedIndex >= 0;
      if (rays.visible) {
        const origin = artwork.position;
        nodes.forEach((node, i) => {
          const end = node.group.position;
          rayStart[i].copy(origin);
          rayEnd[i].copy(end);
          rayControl[i].copy(origin).add(end).multiplyScalar(0.5);
          rayControl[i].y +=
            (end.y - origin.y) * 0.12 +
            (validResult && i === selectedIndex ? 0.32 * promoted : 0);
          rayControl[i].z += 0.4;
          writeRay(i);
        });
        // The story ray falls into the glass from deep above and behind.
        const story = RAY_COUNT - 1;
        storySource
          .set(-0.75, 2.55, -4.6)
          .multiplyScalar(mobile ? 0.55 : 1)
          .add(origin);
        rayStart[story].copy(storySource);
        rayEnd[story].copy(origin);
        rayControl[story].copy(storySource).add(origin).multiplyScalar(0.5);
        rayControl[story].x -= 0.35;
        rayControl[story].y += 0.5;
        writeRay(story);
        if (validResult) {
          rayUniforms.uReach.value[story] = entering;
          rayTargetPower[story] = THREE.MathUtils.lerp(
            1,
            0.38,
            after(0.7, 1.6),
          );
          rayUniforms.uWidth.value[story] = 0.016;
          rayUniforms.uFlow.value[story] = after(0.4, 1);
          rayColors[story].setHex(reviewing ? 0xf2c58f : 0xd2c6ff);
        }
        rayUniforms.uPower.value[story] =
          rayTargetPower[story] * resultPresence;
        rayGeometry.attributes.position.needsUpdate = true;
        rayGeometry.attributes.aPrev.needsUpdate = true;
        rayGeometry.attributes.aNext.needsUpdate = true;
        const u = streamMaterial.uniforms;
        u.uA0.value.copy(rayStart[story]);
        u.uB0.value.copy(rayControl[story]);
        u.uC0.value.copy(rayEnd[story]);
        if (selectedIndex >= 0) {
          u.uA1.value.copy(rayStart[selectedIndex]);
          u.uB1.value.copy(rayControl[selectedIndex]);
          u.uC1.value.copy(rayEnd[selectedIndex]);
        }
        u.uOpacity.value = resultPresence;
        u.uLane0.value = after(0.2, 0.7) * 0.6;
        u.uLane1.value = decided * (winnerIndex >= 0 ? 1 : 0.45);
        u.uColor.value.setHex(reviewing ? 0xf4cf9f : 0xdcd2ff);
      }
      let sparkCount = 0;
      if (atlas)
        nodes.forEach((node) => {
          const count = activityMap.get(node.teamId)?.pending || 0;
          if (!node.group.visible || node.presence < 0.1) return;
          const n = atlasActivity(0, count, 0).sparks;
          for (let k = 0; k < n; k++) {
            const angle = elapsed * 0.3 + k * 2.399 + node.phase;
            const radius =
              OBJECT_HALF * node.dot.scale.x + 0.12 + (k % 3) * 0.035;
            const offset = sparkCount++ * 3;
            sparkPositions[offset] =
              node.group.position.x + Math.cos(angle) * radius;
            sparkPositions[offset + 1] =
              node.group.position.y + Math.sin(angle) * radius * 0.65;
            sparkPositions[offset + 2] =
              node.group.position.z + Math.sin(angle * 0.7) * 0.1;
          }
        });
      sparks.visible = atlas && sparkCount > 0;
      sparkGeometry.setDrawRange(0, sparkCount);
      if (sparkCount) sparkGeometry.attributes.position.needsUpdate = true;
      rayUniforms.uTime.value = elapsed;
      streamMaterial.uniforms.uTime.value = elapsed;
      // Captions follow their crystals: the destination under the chosen
      // one, and the model's runners-up with their own share of the signal.
      const chosen = selectedIndex >= 0 ? nodes[selectedIndex] : null;
      if (resultLabel.current && chosen && validResult) {
        chosen.group.getWorldPosition(projected).project(camera);
        const pixelsPerUnit =
          height /
          (2 *
            (camera.position.z - chosen.group.position.z) *
            Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
        const halfCaption =
          (labelMeasurements.get(resultLabel.current)?.width || 120) / 2;
        const captionX = THREE.MathUtils.clamp(
          (projected.x * 0.5 + 0.5) * width,
          halfCaption + 12,
          Math.max(halfCaption + 12, width - halfCaption - 12),
        );
        resultLabel.current.dataset.objectPosition = [
          (projected.x * 0.5 + 0.5) * width,
          (-projected.y * 0.5 + 0.5) * height,
          OBJECT_HALF * 2 * chosen.dot.scale.y * pixelsPerUnit,
        ].join(",");
        resultLabel.current.style.left = `${captionX}px`;
        resultLabel.current.style.top = `${
          (-projected.y * 0.5 + 0.5) * height +
          OBJECT_HALF * chosen.dot.scale.y * pixelsPerUnit +
          (mobile ? 8 : 14)
        }px`;
        resultLabel.current.style.opacity = String(promoted * resultPresence);
      }
      runnerLabels.current.forEach((element, teamId) => {
        const index = s.teams.findIndex((t) => t.id === teamId);
        if (!element || index < 0 || !validResult) return;
        const node = nodes[index];
        node.group.getWorldPosition(projected).project(camera);
        const pixelsPerUnit =
          height /
          (2 *
            (camera.position.z - node.group.position.z) *
            Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
        const captionWidth = labelMeasurements.get(element)?.width || 120;
        element.style.left = `${THREE.MathUtils.clamp(
          (projected.x * 0.5 + 0.5) * width +
            OBJECT_HALF * node.dot.scale.x * pixelsPerUnit +
            10,
          12,
          Math.max(12, width - captionWidth - 12),
        )}px`;
        element.style.top = `${(-projected.y * 0.5 + 0.5) * height}px`;
        element.style.opacity = String(decided * resultPresence * 0.9);
      });
      // Large sheets nobody has looked at for a while give their memory back.
      if (sheetCacheDirty || wallClock - lastRelease > 2) {
        retireUnusedSheets(wallClock);
      }
      if (grain) {
        grain.uniforms.uTime.value = elapsed;
        artwork.getWorldPosition(projected).project(camera);
        grain.uniforms.uSculpture.value.set(
          projected.x * 0.5 + 0.5,
          projected.y * 0.5 + 0.5,
        );
        grain.uniforms.uLens.value.set(
          pointer.x * 0.5 + 0.5,
          0.5 - pointer.y * 0.5,
        );
        grain.uniforms.uAspect.value = width / height;
        grain.uniforms.uLensAmount.value = THREE.MathUtils.lerp(
          grain.uniforms.uLensAmount.value,
          moving && !s.workspaceOpen && started < lensActiveUntil ? 1 : 0,
          blend,
        );
        grain.uniforms.uAmount.value = result ? 0 : compose ? 0.003 : 0.006;
      }
      let uploadedAfterRender = false;
      if (failed) return;
      try {
        if (!warmed) {
          warmUp();
          reportStage("shaders");
        }
        if (import.meta.env.DEV) renderer.info.reset();
        if (composer) composer.render();
        else renderer.render(scene, camera);
        const upload = uploads.shift();
        if (upload?.texture) uploadedAfterRender = uploadSheet(upload);
        if (import.meta.env.DEV) {
          renderer.domElement.dataset.liveMeshes = nodes
            .filter((n) => n.live)
            .map((n) => n.teamId || "")
            .join(",");
          renderer.domElement.dataset.sparkCount = String(sparkCount);
          renderer.domElement.dataset.meshStates = JSON.stringify(
            nodes.map((n, i) => [s.teams[i]?.id, n.meshState]),
          );
          renderer.domElement.dataset.requestedSheets = JSON.stringify([
            ...sheets.keys(),
          ]);
          renderer.domElement.dataset.triangles = String(
            renderer.info.render.triangles,
          );
          renderer.domElement.dataset.introShader = String(introMaterial);
          renderer.domElement.dataset.drawCalls = String(
            renderer.info.render.calls,
          );
        }
        if (import.meta.env.DEV)
          renderer.domElement.dataset.sceneFrames = String(
            Number(renderer.domElement.dataset.sceneFrames || 0) + 1,
          );
      } catch {
        fail();
        return;
      }
      // Retain the existing narrow-screen fallback. Desktop demo visuals never
      // lose bloom, particles, or Retina detail because of a slow startup.
      if (
        moving &&
        mobile &&
        elapsed > 3.5 &&
        !qualityReduced &&
        ++framesMeasured <= 100
      ) {
        renderCost += performance.now() - started;
        frameSpan += delta;
        // CPU time alone misses a GPU that cannot keep up at 2x; frame
        // intervals catch both (sustained under ~29 fps steps quality down).
        if (
          framesMeasured === 100 &&
          (renderCost / 100 > 18 || frameSpan / 100 > 1 / 29)
        ) {
          qualityReduced = true;
          resize();
        }
      }
      if (!moving) transitionFrames = 0;
      else if (transitionFrames > 0) transitionFrames--;
      // Behind the workspace the scene is only a backdrop. It glides aside
      // during the wake frames, then holds that frame so the panels (and
      // Safari's compositor) get the whole GPU. Closing wakes it again.
      const animating = moving && !s.workspaceOpen;
      // Static/reduced-motion scenes still need to drain asset work and draw
      // once after an upload, otherwise the final texture stays invisible.
      if (
        animating ||
        transitionFrames > 0 ||
        uploads.length ||
        uploadedAfterRender
      )
        schedule();
    }
    wake.current = () => {
      if (current.current.workspaceOpen) up();
      transitionFrames = 120;
      schedule();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(holder);
    // Moving between monitors may change pixel density without a CSS resize.
    let densityQuery;
    const monitorDensity = () => {
      densityQuery?.removeEventListener("change", densityChanged);
      densityQuery = window.matchMedia(
        `(resolution: ${window.devicePixelRatio || 1}dppx)`,
      );
      densityQuery.addEventListener("change", densityChanged);
    };
    function densityChanged() {
      resize();
      monitorDensity();
    }
    monitorDensity();
    window.addEventListener("pointermove", move, { passive: true });
    window.addEventListener("pointerup", up);
    const scroll = () => {
      layoutDirty = true;
      if (current.current.workspaceOpen) return;
      if (["arrival", "result"].includes(current.current.phase)) {
        transitionFrames = 1;
        schedule();
      } else if (current.current.phase === "atlas") schedule();
    };
    window.addEventListener("scroll", scroll, { passive: true });
    document.addEventListener("visibilitychange", visibility);
    renderer.domElement.addEventListener("pointerdown", down);
    renderer.domElement.addEventListener("pointercancel", up);
    const lost = (e) => {
      e.preventDefault();
      fail();
    };
    renderer.domElement.addEventListener("webglcontextlost", lost);
    let resourcesReleased = false;
    destroyScene = () => {
      if (resourcesReleased) return;
      resourcesReleased = true;
      stopAssetLoads();
      cancelAnimationFrame(frame);
      frame = 0;
      observer.disconnect();
      densityQuery?.removeEventListener("change", densityChanged);
      labelObserver.disconnect();
      observedLabels.clear();
      layoutObserver.disconnect();
      layoutMutations.disconnect();
      observedLayout.clear();
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("scroll", scroll);
      document.removeEventListener("visibilitychange", visibility);
      renderer.domElement.removeEventListener("pointerdown", down);
      renderer.domElement.removeEventListener("pointercancel", up);
      renderer.domElement.removeEventListener("webglcontextlost", lost);
      const geometries = new Set([moonGeometry]),
        materials = new Set([moonMaterial, activeMoonMaterial, orbitMaterial]);
      scene.traverse((o) => {
        if (o.geometry) geometries.add(o.geometry);
        if (o.material)
          (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) =>
            materials.add(m),
          );
      });
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      glow.dispose();
      sheets.forEach(releaseSheet);
      sheets.clear();
      uploads.length = 0;
      environmentBuffer = null;
      emptySheet.dispose();
      environment?.dispose();
      composer?.passes.forEach((pass) => pass.dispose?.());
      composer?.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      wake.current = () => {};
    };
    resize();
    current.current.onReady?.();
    return () => {
      disposed = true;
      destroyScene();
    };
  }, []);

  const selected = teams.find((t) => t.id === selectedTeam);
  const showResult = phase === "result" && selected;
  const focusedIssues = selected
    ? issues.filter((issue) => issue.team_id === selected.id)
    : [];
  return (
    <div
      ref={mount}
      className={`signal-scene phase-${phase}${fallback ? " is-fallback" : ""}${motion ? "" : " is-still"}${selectedTeam && phase === "atlas" ? " is-focused" : ""}${workspaceOpen ? " is-behind-workspace" : ""}`}
    >
      <div className="signal-atmosphere" aria-hidden="true" />
      {fallback && (
        <div className="signal-sculpture-fallback" aria-hidden="true">
          <img src={`${ASSET_BASE}space/sculpture.webp`} alt="" />
        </div>
      )}
      <div className="signal-vignette" aria-hidden="true" />
      {phase === "atlas" && (
        <div className="spatial-labels" aria-label="Explore product teams">
          {teams.map((team, i) => (
            <button
              key={team.id}
              ref={(element) => {
                labels.current[i] = element;
              }}
              className={`spatial-node ${selectedTeam === team.id ? "is-selected" : ""}`}
              onClick={() => onTeamSelect?.(team)}
              aria-label={`Explore ${team.name}`}
              tabIndex={selectedTeam && selectedTeam !== team.id ? -1 : 0}
            >
              <span className="spatial-node-mark">
                {String(i + 1).padStart(2, "0")}
              </span>
              <span className="spatial-node-title">
                <DecodeText
                  text={SHORT_NAMES[i] || team.name}
                  motion={motion}
                />
                <small className="activity-count">
                  {activity?.teams.find((t) => t.id === team.id)
                    ? `${activity.teams.find((t) => t.id === team.id).count.toLocaleString()} cases · ${activity.teams.find((t) => t.id === team.id).pending.toLocaleString()} waiting`
                    : activityStale
                      ? "Activity unavailable"
                      : "Loading activity…"}
                </small>
                {selectedTeam === team.id && (
                  <small>
                    {issues.filter((issue) => issue.team_id === team.id).length}{" "}
                    issue categories
                  </small>
                )}
              </span>
              <span className="spatial-node-plus" aria-hidden="true">
                +
              </span>
            </button>
          ))}
        </div>
      )}
      {phase === "atlas" && selected && (
        <div
          className={`moon-controls${focusedIssues.length > 12 ? " is-overflow" : ""}`}
          key={selected.id}
          aria-label={`Issues for ${selected.name}`}
        >
          {focusedIssues.map((issue, index) => (
            <button
              type="button"
              key={issue.id}
              ref={(element) => {
                if (element) moonLabels.current.set(issue.id, element);
                else moonLabels.current.delete(issue.id);
              }}
              className={`issue-moon${activeIssueId === issue.id ? " is-active" : ""}`}
              data-issue-id={issue.id}
              aria-pressed={selectedIssueId === issue.id}
              aria-label={`Explore issue: ${issue.label.split(" :: ").pop()}`}
              onPointerEnter={() => onIssueHover?.(issue.id)}
              onPointerLeave={(e) => {
                if (document.activeElement !== e.currentTarget)
                  onIssueHover?.(null);
              }}
              onFocus={() => onIssueHover?.(issue.id)}
              onBlur={() => onIssueHover?.(null)}
              onClick={() => onIssueSelect?.(issue.id)}
            >
              <span className="moon-number" aria-hidden="true">
                {String(index + 1).padStart(2, "0")}
              </span>
              <span className="moon-tooltip" aria-hidden="true">
                {issue.label.split(" :: ").pop()}
              </span>
            </button>
          ))}
        </div>
      )}
      {showResult && (
        <div
          className={`result-destination ${resultNeedsReview ? "needs-review" : ""}`}
          ref={resultLabel}
          aria-hidden="true"
        >
          <i className="result-leader" />
          <span>
            {resultNeedsReview ? "SUGGESTED · REVIEW NEEDED" : "DESTINATION"}
            {" · "}
            {selected.id}
          </span>
          <strong>
            {SHORT_NAMES[teams.findIndex((t) => t.id === selectedTeam)] ||
              selected.name}
          </strong>
          {Number.isFinite(resultConfidence) && (
            <small>{Math.round(resultConfidence * 100)}% team confidence</small>
          )}
        </div>
      )}
      {showResult &&
        !fallback &&
        resultAlternatives
          .filter((alt) => alt.team_id !== selectedTeam)
          .slice(0, 2)
          .map((alt) => {
            const index = teams.findIndex((t) => t.id === alt.team_id);
            if (index < 0) return null;
            const share = Math.round((Number(alt.confidence) || 0) * 100);
            return (
              <div
                key={alt.team_id}
                className="result-runner"
                aria-hidden="true"
                ref={(element) => {
                  if (element) runnerLabels.current.set(alt.team_id, element);
                  else runnerLabels.current.delete(alt.team_id);
                }}
              >
                {SHORT_NAMES[index] || teams[index].name}
                <b>{share < 1 ? "<1" : share}%</b>
              </div>
            );
          })}
      {fallback && phase === "atlas" && selected && (
        <p className="scene-fallback-context">
          {issues.filter((issue) => issue.team_id === selected.id).length} issue
          categories in this team
        </p>
      )}
    </div>
  );
}
