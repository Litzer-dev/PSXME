import { setupStudio, refreshRanges } from './studio.js';
import * as THREE from 'three';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { snapshotRig, writeGLB, godotBundle } from './character_export.js';
import { MixamoRetargeter } from './mixamo_retarget.js?v=20261222d';

// ---------- State ----------
const state = {
  rigId: 'male_1',
  activeSide: 'front',
  rigInfo: null,
  silhouettes: { front: null, back: null },
  photos: {
    front: { id: null, img: null, align: defaultAlign(), autoAlign: defaultAlign() },
    back: { id: null, img: null, align: defaultAlign(), autoAlign: defaultAlign() },
  },
  faceId: null,
  faceViews: {},
  bakedBlobUrl: null,
  bakedBlob: null,
  activeScanId: null,
  activeScanName: null,
  galleryGender: 'male',
  animMode: 'idle',
  isBaking: false,
  bakeTimer: null,
};

function defaultAlign() {
  return { scale: 1.0, offset_x: 0.0, offset_y: 0.0, stretch_x: 1.0, flip_x: false, pose_warp: 0.45 };
}

// ---------- DOM refs ----------
const $ = (id) => document.getElementById(id);
const statusText = $('statusText');
const btnBake = $('btnBake');
const chkRemoveBg = $('chkRemoveBg');
const alignCanvas = $('alignCanvas');
const alignCtx = alignCanvas.getContext('2d');
const atlasPreview = $('atlasPreview');
const atlasMode = $('atlasMode');
const glCanvas = $('glCanvas');
const viewportFrame = $('viewportFrame');
const crtOverlay = $('crtOverlay');
const hudRes = $('hudRes');
const hudRig = $('hudRig');

function setStatus(msg) {
  statusText.textContent = msg;
  if ($('exportDialog').open) $('exportStatus').textContent = msg;
}

// ---------- Three.js PSX Viewport ----------
const renderer = new THREE.WebGLRenderer({
  canvas: glCanvas,
  antialias: false,
  preserveDrawingBuffer: true,
  alpha: false,
});
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.setClearColor(0x0d1016, 1);

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 50);
camera.position.set(0, 1.17, 3.16);

const controls = new OrbitControls(camera, glCanvas);
controls.addEventListener('start', () => {
  document.querySelectorAll('[data-cam]').forEach(btn => btn.setAttribute('aria-pressed', 'false'));
});
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 0.86, 0);
controls.minDistance = 0.7;
controls.maxDistance = 6.5;
controls.update();

// Classic PSX-style simple vertex-friendly lighting
const hemiLight = new THREE.HemisphereLight(0xdfe8ff, 0x635c83, 1.55);
scene.add(hemiLight);
const keyLight = new THREE.DirectionalLight(0xfff4e0, 1.65);
keyLight.position.set(1.8, 2.8, 2.5);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0xa599ff, 1.1);
rimLight.position.set(-2.0, 1.6, -2.2);
scene.add(rimLight);

// Keep the studio backdrop and floor in the render for screenshots and GIFs.
const backdrop = document.createElement('canvas');
backdrop.width = backdrop.height = 512;
const ctx = backdrop.getContext('2d');
const light = ctx.createRadialGradient(256, 215, 12, 256, 220, 360);
light.addColorStop(0, '#68678e');
light.addColorStop(0.55, '#3a3e5a');
light.addColorStop(1, '#1e2032');
ctx.fillStyle = light;
ctx.fillRect(0, 0, 512, 512);
scene.background = new THREE.CanvasTexture(backdrop);
scene.background.colorSpace = THREE.SRGBColorSpace;

// Fade the grid toward the horizon to avoid aliasing at 180p and 240p.
const floor = new THREE.Mesh(new THREE.PlaneGeometry(24, 24), new THREE.ShaderMaterial({
  transparent: true, depthWrite: false,
  uniforms: { showRing: { value: 1 } },
  vertexShader: `
    varying vec2 planePoint;
    void main() {
      planePoint = position.xy;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
    }`,
  fragmentShader: `
    uniform float showRing;
    varying vec2 planePoint;
    void main() {
      vec2 grid = planePoint * 2.5;
      vec2 d = abs(fract(grid - .5) - .5) / max(fwidth(grid), vec2(.0001));
      float r = length(planePoint);
      float fade = 1. - smoothstep(.9, 3.9, r);
      float line = (1. - smoothstep(0., .85, min(d.x, d.y))) * fade;
      float ring = 1. - smoothstep(.001, max(fwidth(r), .003), abs(r - .52));
      float disk = 1. - smoothstep(.51, .52, r);
      gl_FragColor = vec4(mix(vec3(.68,.7,.96),vec3(.77,.69,1.),ring),
                          .18 * line + showRing * (.66 * ring + .065 * disk));
    }`,
}));
floor.rotation.x = -Math.PI / 2;
floor.position.y = -.009;
floor.renderOrder = -2;
scene.add(floor);
const shadow = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 1.1), new THREE.ShaderMaterial({
  transparent: true, depthWrite: false,
  vertexShader: 'varying vec2 st; void main(){st=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader: 'varying vec2 st; void main(){float d=length(st-.5);gl_FragColor=vec4(.05,.04,.12,.67*(1.-smoothstep(.04,.5,d)));}',
}));
shadow.rotation.x = -Math.PI / 2;
scene.add(shadow);

const mixamo = new MixamoRetargeter();
const playCtrl = {
  active: false,
  keys: new Set(),
  pos: new THREE.Vector3(0, 0, 0),
  yaw: 0,
  velY: 0,
  onGround: true,
  jumpTimer: 0,
};

// PSX Shader Uniforms (shared across materials)
const psxUniforms = {
  uSnapRes: { value: new THREE.Vector2(160, 120) },
  uUseAffine: { value: 1.0 },
};

let rigRoot = null;
let rigMeshes = [];
let bonesByName = {};
let boneRestQuats = {};
let currentTexture = null;
let rigNormScale = 1.0;
let hairShellMesh = null;
let hairShellTexture = null;
let hairShellRestWorld = null;

const gltfLoader = new GLTFLoader();
const hairGlbCache = new Map();

let hairRevision = 0;
let colorRevision = 0;
const hairState = {
  manual: false,
  heightScale: 1.0,
  widthScale: 1.0,
  offsetY: 0.0,
  colorRgb: [48, 36, 28],
  activeGlbUrl: null,
};

function rgbToHex([r, g, b]) {
  return (
    '#' +
    [r, g, b]
      .map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0'))
      .join('')
  );
}

function hexToRgb(hex) {
  const clean = hex.replace('#', '');
  if (clean.length !== 6) return [48, 36, 28];
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

function createPSXHairTexture(rgb) {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d');
  const [r, g, b] = rgb || [48, 36, 28];

  const imgData = ctx.createImageData(64, 64);
  const d = imgData.data;
  const bayer = [
    [0, 8, 2, 10],
    [12, 4, 14, 6],
    [3, 11, 1, 9],
    [15, 7, 13, 5],
  ];
  for (let y = 0; y < 64; y++) {
    // Gentle crown-to-ends shading + vertical PS1 hair strand variation
    const vShade = 0.84 + 0.24 * (y / 63);
    for (let x = 0; x < 64; x++) {
      const strand = Math.sin(x * 1.35) * 0.08 + Math.sin(x * 3.1 + y * 0.15) * 0.05;
      const mul = vShade + strand;
      const bOff = (bayer[y & 3][x & 3] / 16 - 0.5) * 8;
      const i = (y * 64 + x) * 4;
      d[i] = Math.max(0, Math.min(255, Math.round((r * mul + bOff) / 8) * 8));
      d[i + 1] = Math.max(0, Math.min(255, Math.round((g * mul + bOff) / 8) * 8));
      d[i + 2] = Math.max(0, Math.min(255, Math.round((b * mul + bOff) / 8) * 8));
      d[i + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  return configurePSXTexture(tex);
}

function removeHairShell() {
  hairRevision++;
  if (hairShellMesh) {
    hairShellMesh.parent?.remove(hairShellMesh);
    hairShellMesh.geometry.dispose();
    if (hairShellMesh.material) hairShellMesh.material.dispose();
    hairShellMesh = null;
  }
  if (hairShellTexture) {
    hairShellTexture.dispose();
    hairShellTexture = null;
  }
  hairShellRestWorld = null;
}

function getHeadBone() {
  return bonesByName['head'] || bonesByName['Head'] || null;
}

function updateHairShellTransform() {
  if (!hairShellMesh || !hairShellRestWorld || !rigRoot) return;
  const headBone = getHeadBone();
  if (!headBone) return;

  const prevAnim = state.animMode;
  const prevRotY = rigRoot.rotation.y;
  const prevPos = rigRoot.position.clone();
  resetBonesToRest();
  rigRoot.position.set(0, 0, 0);
  rigRoot.rotation.y = 0;
  rigRoot.updateMatrixWorld(true);

  const headWorld = new THREE.Vector3();
  headBone.getWorldPosition(headWorld);
  const invHead = headBone.matrixWorld.clone().invert();

  // Measure the active rig's EXACT skinned skull vertex bounds in world space (rest pose)
  // using SkinnedMesh.getVertexPosition() so bindMatrix + bone transforms are applied!
  let hMinX = Infinity, hMaxX = -Infinity;
  let hMinY = Infinity, hMaxY = -Infinity;
  let hMinZ = Infinity, hMaxZ = -Infinity;
  const vTmp = new THREE.Vector3();
  for (const m of rigMeshes) {
    if (!m.visible || !m.geometry?.attributes?.position) continue;
    m.updateWorldMatrix(true, false);
    if (m.skeleton) m.skeleton.update();
    const pa = m.geometry.attributes.position;
    for (let i = 0; i < pa.count; i++) {
      if (typeof m.getVertexPosition === 'function') {
        m.getVertexPosition(i, vTmp).applyMatrix4(m.matrixWorld);
      } else {
        vTmp.fromBufferAttribute(pa, i).applyMatrix4(m.matrixWorld);
      }
      if (vTmp.y >= headWorld.y - 0.02 && Math.abs(vTmp.x - headWorld.x) <= 0.16) {
        if (vTmp.x < hMinX) hMinX = vTmp.x;
        if (vTmp.x > hMaxX) hMaxX = vTmp.x;
        if (vTmp.y < hMinY) hMinY = vTmp.y;
        if (vTmp.y > hMaxY) hMaxY = vTmp.y;
        if (vTmp.z < hMinZ) hMinZ = vTmp.z;
        if (vTmp.z > hMaxZ) hMaxZ = vTmp.z;
      }
    }
  }

  const hasSkull = Number.isFinite(hMinX) && hMaxX > hMinX && hMaxY > hMinY;
  const offX = hasSkull ? 0.5 * (hMinX + hMaxX) : headWorld.x;
  const offZ = hasSkull ? 0.5 * (hMinZ + hMaxZ) + 0.006 : headWorld.z;
  const skullTopY = hasSkull ? hMaxY : 1.730;
  const skullHalfW = hasSkull ? 0.5 * (hMaxX - hMinX) : 0.082;
  const skullHalfD = hasSkull ? 0.5 * (hMaxZ - hMinZ) : 0.095;

  // Guarantee ~1.2cm clearance outside the active rig's skull so forehead & temples never poke through
  const autoFitX = Math.max(1.06, Math.min(1.35, (skullHalfW + 0.012) / 0.082));
  const autoFitZ = Math.max(1.08, Math.min(1.35, (skullHalfD + 0.014) / 0.095));
  const autoOffY = (skullTopY - 1.732) + 0.010;

  const posAttr = hairShellMesh.geometry.attributes.position;
  const arr = posAttr.array;
  const tmp = new THREE.Vector3();
  const pivotY = 1.62;
  const pivotZ = 0.0;

  for (let i = 0; i < posAttr.count; i++) {
    const i3 = i * 3;
    const wx = hairShellRestWorld[i3];
    const wy = hairShellRestWorld[i3 + 1];
    const wz = hairShellRestWorld[i3 + 2];

    const sx = wx * (hairState.widthScale * autoFitX) + offX;
    const sy = pivotY + (wy - pivotY) * hairState.heightScale + autoOffY + hairState.offsetY;
    const sz = pivotZ + (wz - pivotZ) * ((0.5 + 0.5 * hairState.widthScale) * autoFitZ) + offZ;

    tmp.set(sx, sy, sz).applyMatrix4(invHead);
    arr[i3] = tmp.x;
    arr[i3 + 1] = tmp.y;
    arr[i3 + 2] = tmp.z;
  }
  posAttr.needsUpdate = true;
  hairShellMesh.geometry.computeVertexNormals();
  hairShellMesh.geometry.computeBoundingBox();
  hairShellMesh.geometry.computeBoundingSphere();

  rigRoot.position.copy(prevPos);
  rigRoot.rotation.y = prevRotY;
  rigRoot.updateMatrixWorld(true);
  state.animMode = prevAnim;
}

async function loadModularHairGLB(glbUrl) {
  removeHairShell();
  const revision = hairRevision;
  if (!glbUrl) return;
  const headBone = getHeadBone();
  if (!headBone) {
    setStatus('Head bone not ready yet — wait for rig to load');
    return;
  }

  try {
    let baseGeom = hairGlbCache.get(glbUrl);
    if (!baseGeom) {
      const gltf = await new Promise((resolve, reject) => gltfLoader.load(glbUrl, resolve, undefined, reject));
      gltf.scene.updateMatrixWorld(true);
      let srcMesh = null;
      gltf.scene.traverse((c) => {
        if (c.isMesh && !srcMesh) srcMesh = c;
      });
      if (!srcMesh) return;
      baseGeom = srcMesh.geometry.clone();
      baseGeom.applyMatrix4(srcMesh.matrixWorld);
      hairGlbCache.set(glbUrl, baseGeom);
    }

    if (revision !== hairRevision) return;
    const geom = baseGeom.clone();
    hairShellRestWorld = new Float32Array(geom.attributes.position.array);
    hairState.activeGlbUrl = glbUrl;

    hairShellTexture = createPSXHairTexture(hairState.colorRgb);
    const mat = createPSXMaterial(hairShellTexture);
    mat.side = THREE.DoubleSide;

    hairShellMesh = new THREE.Mesh(geom, mat);
    hairShellMesh.name = 'PSXME_Modular_Hair';
    hairShellMesh.frustumCulled = false;
    headBone.add(hairShellMesh);

    updateHairShellTransform();
    setStatus(`Applied hairstyle: ${$('selHairStyle').selectedOptions[0]?.textContent || glbUrl}`);
  } catch (err) {
    console.error('Failed loading modular hair GLB:', glbUrl, err);
    setStatus(`Hair load error: ${err.message}`);
  }
}

function buildHairShellFromProfile(hp) {
  const badge = $('hairStyleBadge');
  if (!hp || !hp.detected) {
    if ($('selHairStyle').value === 'auto') removeHairShell();
    badge.textContent = 'AI Hair: manual select';
    return;
  }
  badge.textContent = `AI Hair: ${hp.style_label}`;
  if (!hairState.manual && hp.hair_color) {
    hairState.colorRgb = hp.hair_color;
    const hex = rgbToHex(hp.hair_color);
    $('inpHairColor').value = hex;
    $('valHairColor').textContent = hex;
  }
  const style = $('selHairStyle').value;
  loadModularHairGLB(style === 'auto' ? hp.glb_url : `/assets/hairstyles/${style}.glb`);
}

function syncHairSliders() {
  $('rngHairHeight').value = hairState.heightScale.toFixed(2);
  $('valHairHeight').textContent = `${hairState.heightScale.toFixed(2)}×`;
  $('rngHairWidth').value = hairState.widthScale.toFixed(2);
  $('valHairWidth').textContent = `${hairState.widthScale.toFixed(2)}×`;
  $('rngHairLength').value = hairState.offsetY.toFixed(3);
  $('valHairLength').textContent = `${hairState.offsetY >= 0 ? '+' : ''}${hairState.offsetY.toFixed(2)}m`;
  refreshRanges();
}

function createPSXMaterial(mapTexture) {
  const mat = new THREE.MeshLambertMaterial({
    map: mapTexture,
    side: THREE.FrontSide,
  });

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uSnapRes = psxUniforms.uSnapRes;
    shader.uniforms.uUseAffine = psxUniforms.uUseAffine;

    shader.vertexShader =
      `uniform vec2 uSnapRes;\nuniform float uUseAffine;\nvarying float vPsxW;\n` +
      shader.vertexShader;

    shader.vertexShader = shader.vertexShader.replace(
      '#include <project_vertex>',
      `#include <project_vertex>
      if (uSnapRes.x > 1.0) {
        vec4 snapped = gl_Position;
        snapped.xyz = gl_Position.xyz / gl_Position.w;
        snapped.xy = floor(uSnapRes * snapped.xy + 0.5) / uSnapRes;
        snapped.xyz *= gl_Position.w;
        gl_Position = snapped;
      }
      vPsxW = max(gl_Position.w, 0.0001);
      #ifdef USE_MAP
        if (uUseAffine > 0.5) {
          vMapUv *= vPsxW;
        }
      #endif`
    );

    shader.fragmentShader =
      `uniform float uUseAffine;\nvarying float vPsxW;\n` +
      shader.fragmentShader;

    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <map_fragment>',
      `#ifdef USE_MAP
        vec2 psxUv = (uUseAffine > 0.5) ? (vMapUv / vPsxW) : vMapUv;
        vec4 sampledDiffuseColor = texture2D( map, psxUv );
        diffuseColor *= sampledDiffuseColor;
      #endif`
    );
  };
  mat.customProgramCacheKey = () => 'psxme-ps1-lambert-v1';
  return mat;
}

function configurePSXTexture(tex) {
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

function getVertexArmSign(mesh, vertIdx, isPackRig) {
  if (!isPackRig || !mesh.isSkinnedMesh || !mesh.skeleton) return 0;
  const si = mesh.geometry.attributes.skinIndex;
  const sw = mesh.geometry.attributes.skinWeight;
  if (!si || !sw) return 0;
  const bones = mesh.skeleton.bones;
  let wL = 0;
  let wR = 0;
  for (let c = 0; c < 4; c++) {
    const w = sw.getComponent(vertIdx, c);
    if (w <= 0.01) continue;
    const b = bones[si.getComponent(vertIdx, c)];
    if (!b) continue;
    const bn = b.name.toLowerCase();
    if (bn.includes('upperarml') || bn.includes('lowerarml') || bn.includes('handl')) wL += w;
    else if (bn.includes('upperarmr') || bn.includes('lowerarmr') || bn.includes('handr')) wR += w;
  }
  if (wL > 0.25 && wL >= wR) return 1.0;
  if (wR > 0.25) return -1.0;
  return 0;
}

function applyPackAPoseToPoint(p, armSign) {
  if (!armSign) return p;
  const pivX = armSign * 0.165;
  const pivY = 1.415;
  const dx = p.x - pivX;
  const dy = p.y - pivY;
  const ang = ((24.0 * Math.PI) / 180.0) * armSign;
  const ca = Math.cos(ang);
  const sa = Math.sin(ang);
  p.x = pivX + dx * ca - dy * sa;
  p.y = pivY + dx * sa + dy * ca;
  return p;
}

function buildAtlasUVsForMesh(mesh, isPackRig = true) {
  if (mesh.userData.atlasUv) return;
  if (mesh.geometry.index) {
    mesh.geometry = mesh.geometry.toNonIndexed();
  }
  const posAttr = mesh.geometry.attributes.position;
  const uvAttr = mesh.geometry.attributes.uv;
  if (!posAttr || !uvAttr) return;

  mesh.userData.origUv = new Float32Array(uvAttr.array);

  // Transform rest-pose local vertices into canonical 1.73m normalized space
  // (using the EXACT same min/max normalization as backend/fbx_mesh.py so UVs align to 0.0001m!)
  mesh.updateWorldMatrix(true, false);
  const matW = mesh.matrixWorld;
  const count = posAttr.count;
  const atlasUv = new Float32Array(count * 2);

  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  const tmp = new THREE.Vector3();
  for (let i = 0; i < count; i++) {
    tmp.fromBufferAttribute(posAttr, i).applyMatrix4(matW);
    if (tmp.x < minX) minX = tmp.x;
    if (tmp.x > maxX) maxX = tmp.x;
    if (tmp.y < minY) minY = tmp.y;
    if (tmp.y > maxY) maxY = tmp.y;
    if (tmp.z < minZ) minZ = tmp.z;
    if (tmp.z > maxZ) maxZ = tmp.z;
  }
  const hSpan = maxY - minY;
  const nScale = hSpan > 1e-4 ? 1.73 / hSpan : 1.0;
  const cx = 0.5 * (minX + maxX);
  const cz = 0.5 * (minZ + maxZ);

  const normVert = (outV, idx) => {
    outV.fromBufferAttribute(posAttr, idx).applyMatrix4(matW);
    outV.set((outV.x - cx) * nScale, (outV.y - minY) * nScale, (outV.z - cz) * nScale);
    return applyPackAPoseToPoint(outV, getVertexArmSign(mesh, idx, isPackRig));
  };

  const PROJ_X_MIN = -0.48;
  const PROJ_X_MAX = 0.48;
  const PROJ_Y_MIN = -0.08;
  const PROJ_Y_MAX = 1.84;

  const v0 = new THREE.Vector3();
  const v1 = new THREE.Vector3();
  const v2 = new THREE.Vector3();
  const e1 = new THREE.Vector3();
  const e2 = new THREE.Vector3();
  const fn = new THREE.Vector3();

  for (let i = 0; i < count; i += 3) {
    normVert(v0, i);
    normVert(v1, i + 1);
    normVert(v2, i + 2);

    e1.subVectors(v1, v0);
    e2.subVectors(v2, v0);
    fn.crossVectors(e1, e2);
    const isFront = fn.z >= 0.0;
    const triCx = (v0.x + v1.x + v2.x) / 3.0;
    const triCy = (v0.y + v1.y + v2.y) / 3.0;
    const isHead = triCy >= 1.47 && Math.abs(triCx) <= 0.115;

    const verts = [v0, v1, v2];
    for (let k = 0; k < 3; k++) {
      const p = verts[k];
      const wx = isFront ? p.x : -p.x;
      let u, v;
      if (isHead) {
        const hxn = Math.max(0, Math.min(1, (wx + 0.115) / 0.230));
        const hyn = Math.max(0, Math.min(1, (p.y - 1.440) / 0.300));
        u = isFront ? 0.03 + hxn * 0.44 : 0.53 + hxn * 0.44;
        v = 0.71 + hyn * 0.27;
      } else {
        const bxn = Math.max(0, Math.min(1, (wx - PROJ_X_MIN) / (PROJ_X_MAX - PROJ_X_MIN)));
        const byn = Math.max(0, Math.min(1, (p.y + 0.06) / 1.62));
        u = isFront ? 0.02 + bxn * 0.46 : 0.52 + bxn * 0.46;
        v = 0.02 + byn * 0.66;
      }
      atlasUv[(i + k) * 2] = u;
      atlasUv[(i + k) * 2 + 1] = v;
    }
  }
  mesh.userData.atlasUv = atlasUv;
}

function setRigUVMode(useAtlas) {
  for (const mesh of rigMeshes) {
    const src = useAtlas ? mesh.userData.atlasUv : mesh.userData.origUv;
    const uvAttr = mesh.geometry?.attributes?.uv;
    if (!src || !uvAttr || uvAttr.array.length !== src.length) continue;
    uvAttr.array.set(src);
    uvAttr.needsUpdate = true;
  }
}

function applyTextureToRig(img) {
  setRigUVMode(true);
  const tex = configurePSXTexture(new THREE.Texture(img));
  if (currentTexture) currentTexture.dispose();
  currentTexture = tex;
  for (const mesh of rigMeshes) {
    for (const material of [mesh.material].flat()) {
      material.map = tex;
      material.needsUpdate = true;
    }
  }
}

function updateViewportResolution() {
  const rect = viewportFrame.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const w = Math.max(1, Math.floor(rect.width));
  const h = Math.max(1, Math.floor(rect.height));
  const aspect = w / h;

  const targetH = parseInt($('selRenderRes').value, 10);
  if (targetH > 0) {
    const targetW = Math.max(64, Math.round(targetH * aspect));
    renderer.setPixelRatio(1);
    renderer.setSize(targetW, targetH, false);
    hudRes.textContent = `${targetW}×${targetH} · PSX`;
  } else {
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h, false);
    hudRes.textContent = `${w}×${h} · HD`;
  }
  camera.aspect = aspect;
  camera.updateProjectionMatrix();
}

function updatePSXShaderUniforms() {
  const jitter = parseInt($('rngJitter').value, 10);
  $('valJitter').textContent = jitter === 0 ? 'Off' : String(jitter);
  if (jitter <= 0) {
    psxUniforms.uSnapRes.value.set(0, 0);
  } else {
    // Lower grid resolution = stronger vertex wobble; invert slider intuitively?
    // Actually: slider 0=Off, 10..320 maps to snap grid (higher slider = MORE jitter -> lower grid)
    const gridX = Math.max(48, 360 - jitter);
    const gridY = Math.round(gridX * 0.75);
    psxUniforms.uSnapRes.value.set(gridX, gridY);
  }
  psxUniforms.uUseAffine.value = $('chkAffine').checked ? 1.0 : 0.0;
  crtOverlay.classList.toggle('is-off', !$('chkCrt').checked);
}

// ---------- Procedural Rig Animation ----------
const clock = new THREE.Clock();

function resetBonesToRest() {
  for (const [name, bone] of Object.entries(bonesByName)) {
    if (boneRestQuats[name]) {
      bone.quaternion.copy(boneRestQuats[name]);
    }
  }
}

function applyBoneEulerDelta(name, rx, ry, rz) {
  const bone = bonesByName[name];
  const rest = boneRestQuats[name];
  if (!bone || !rest) return;
  const qDelta = new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz, 'XYZ'));
  bone.quaternion.copy(rest).multiply(qDelta);
}

function updateAnimation(dt, t) {
  if (!rigRoot) return;

  // Live Playable WASD Third-Person Mode
  if (playCtrl.active) {
    updatePlayController(dt);
    if (mixamo.ready) {
      mixamo.update(dt, rigRoot);
    }
    return;
  }

  if (state.animMode === 'apose') {
    rigRoot.rotation.y = 0;
    if (mixamo.ready) {
      mixamo.applyAPose(rigRoot);
    } else {
      resetBonesToRest();
    }
    return;
  }

  if (state.animMode === 'turntable') {
    rigRoot.rotation.y = t * 0.85;
    if (mixamo.ready) {
      mixamo.play('idle', 0.2);
      mixamo.update(dt, rigRoot);
    }
    return;
  }

  rigRoot.rotation.y = 0;

  // Use real Mixamo Locomotion Pack animations when loaded
  if (mixamo.ready) {
    mixamo.play(state.animMode, 0.16);
    mixamo.update(dt, rigRoot);
    return;
  }

  // Brief fallback while Mixamo clips finish loading
  resetBonesToRest();
  const breath = Math.sin(t * 2.1);
  applyBoneEulerDelta('chest', breath * 0.025, 0, 0);
}

function updatePlayController(dt) {
  const stepDt = Math.min(dt, 0.05);
  const k = playCtrl.keys;
  const fwd = (k.has('KeyW') || k.has('ArrowUp') ? 1 : 0) - (k.has('KeyS') || k.has('ArrowDown') ? 1 : 0);
  const right = (k.has('KeyD') || k.has('ArrowRight') ? 1 : 0) - (k.has('KeyA') || k.has('ArrowLeft') ? 1 : 0);
  const sprint = k.has('ShiftLeft') || k.has('ShiftRight');

  // Camera-relative horizontal forward & right basis vectors
  const camFwd = new THREE.Vector3();
  camera.getWorldDirection(camFwd);
  camFwd.y = 0;
  if (camFwd.lengthSq() < 1e-4) camFwd.set(0, 0, -1);
  camFwd.normalize();
  const camRight = new THREE.Vector3().crossVectors(camFwd, new THREE.Vector3(0, 1, 0)).normalize();

  const move = new THREE.Vector3();
  move.addScaledVector(camFwd, fwd);
  move.addScaledVector(camRight, right);

  let clipName = 'idle';
  const speed = sprint ? 3.8 : 1.75;

  if (move.lengthSq() > 0.01) {
    move.normalize();
    const dx = move.x * speed * stepDt;
    const dz = move.z * speed * stepDt;
    playCtrl.pos.x = Math.max(-7.5, Math.min(7.5, playCtrl.pos.x + dx));
    playCtrl.pos.z = Math.max(-7.5, Math.min(7.5, playCtrl.pos.z + dz));

    // Smoothly rotate character toward camera forward when strafing, or toward travel direction when running/walking
    const isPureStrafe = fwd === 0 && right !== 0;
    const targetYaw = isPureStrafe
      ? Math.atan2(camFwd.x, camFwd.z)
      : Math.atan2(move.x, move.z);
    let diff = targetYaw - playCtrl.yaw;
    while (diff > Math.PI) diff -= Math.PI * 2;
    while (diff < -Math.PI) diff += Math.PI * 2;
    playCtrl.yaw += diff * Math.min(1, stepDt * 12);

    if (isPureStrafe) {
      if (right < 0) clipName = sprint ? 'strafe_left_run' : 'strafe_left';
      else clipName = sprint ? 'strafe_right_run' : 'strafe_right';
    } else {
      clipName = sprint ? 'run' : 'walk';
    }
  }

  // Parabolic jump physics
  if (!playCtrl.onGround) {
    playCtrl.velY -= 14.5 * stepDt;
    playCtrl.pos.y += playCtrl.velY * stepDt;
    if (playCtrl.pos.y <= 0) {
      playCtrl.pos.y = 0;
      playCtrl.velY = 0;
      playCtrl.onGround = true;
    }
  }
  if (playCtrl.jumpTimer > 0) {
    playCtrl.jumpTimer = Math.max(0, playCtrl.jumpTimer - stepDt);
    clipName = 'jump';
  }

  // Move rig & follow smoothly with OrbitControls camera
  const prevPos = rigRoot.position.clone();
  rigRoot.position.copy(playCtrl.pos);
  rigRoot.rotation.y = playCtrl.yaw;

  const deltaPos = rigRoot.position.clone().sub(prevPos);
  camera.position.add(deltaPos);
  controls.target.set(playCtrl.pos.x, playCtrl.pos.y + 0.95, playCtrl.pos.z);

  if (mixamo.ready) {
    mixamo.play(clipName, clipName === 'jump' ? 0.08 : 0.14);
  }
}

function setPlayMode(enabled) {
  floor.material.uniforms.showRing.value = enabled ? 0 : 1;
  document.querySelectorAll('[data-cam]').forEach(btn => btn.setAttribute('aria-pressed', String(!enabled && btn.dataset.cam === 'front')));
  playCtrl.active = enabled;
  playCtrl.keys.clear();
  $('btnPlayMode').classList.toggle('is-active', enabled);
  $('btnPlayMode').textContent = enabled ? 'Exit WASD' : 'Play WASD';
  $('hudPlayBanner').hidden = !enabled;

  if (enabled) {
    playCtrl.pos.set(0, 0, 0);
    playCtrl.yaw = 0;
    playCtrl.velY = 0;
    playCtrl.onGround = true;
    playCtrl.jumpTimer = 0;
    if (rigRoot) {
      rigRoot.position.set(0, 0, 0);
      rigRoot.rotation.y = 0;
    }
    // Classic PS1 third-person behind-shoulder camera
    camera.position.set(0, 1.95, -3.1);
    controls.target.set(0, 0.95, 0);
    controls.update();
    setStatus('Playable PSX Mode — use WASD, Shift to run, Space to jump');
  } else {
    playCtrl.pos.set(0, 0, 0);
    if (rigRoot) {
      rigRoot.position.set(0, 0, 0);
      rigRoot.rotation.y = 0;
    }
    camera.position.set(0, 1.17, 3.16);
    controls.target.set(0, 0.86, 0);
    controls.update();
    setStatus('Preview mode');
  }
}

function animate() {
  requestAnimationFrame(animate);
  const dt = clock.getDelta();
  const t = clock.elapsedTime;
  updateAnimation(dt, t);
  if (rigRoot) {
    shadow.position.set(rigRoot.position.x, 0, rigRoot.position.z);
    floor.position.set(Math.round(rigRoot.position.x / .4) * .4, -.009, Math.round(rigRoot.position.z / .4) * .4);
  }
  controls.update();
  renderer.render(scene, camera);
}

// ---------- Load Rig FBX (supports switching Male 1-4 / Female 1-4 packs) ----------
let loadedPackUrl = null;
let loadedPackObj = null;

async function loadCharacterRig(rigId = 'male_1') {
  state.rigId = rigId;
  setStatus(`Loading ${rigId}...`);
  const info = await fetch(`/api/rig/info?rig_id=${encodeURIComponent(rigId)}`).then((r) => r.json());
  state.rigInfo = info;
  hudRig.textContent = `${info.rig_name} · ${info.vertices} verts · ${info.triangles} tris`;
  if (info.hardware) {
    const hwEl = $('hwBadge');
    hwEl.textContent = info.hardware.badge;
    if (info.hardware.install_hint) {
      hwEl.title = `Tip: ${info.hardware.install_hint}`;
    }
  }

  // Load front & back rig silhouettes for alignment canvas
  const loadImg = (url) =>
    new Promise((resolve) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.src = url;
    });
  [state.silhouettes.front, state.silhouettes.back] = await Promise.all([
    loadImg(info.silhouette_front_url),
    loadImg(info.silhouette_back_url),
  ]);
  drawAlignmentCanvas();

  const hasCustomPhotos = Boolean(state.photos.front.id || state.photos.back.id);
  const defaultTex = configurePSXTexture(new THREE.TextureLoader().load(info.default_texture_url));
  if (!hasCustomPhotos) {
    if (currentTexture) currentTexture.dispose();
    currentTexture = defaultTex;
    atlasPreview.src = info.default_texture_url;
    atlasMode.textContent = info.rig_name;
  }

  const activateMeshInPack = (obj) => {
    const targetName = (info.mesh_name || '').toLowerCase();
    rigMeshes = [];

    // Restore saved pack rest pose before toggling active mesh & measuring bounds
    if (obj.userData.outermostBones && obj.userData.boneRestQuats) {
      bonesByName = obj.userData.outermostBones;
      boneRestQuats = obj.userData.boneRestQuats;
      resetBonesToRest();
      if (obj.userData.pelvisRestPos && (bonesByName['Hip'] || bonesByName['pelvis'])) {
        const pBone = bonesByName['Hip'] || bonesByName['pelvis'];
        pBone.position.copy(obj.userData.pelvisRestPos);
      }
    } else {
      // Collect ONLY the FIRST (outermost) bone of each name in top-down order.
      // Multi-mesh Blender FBX packs nest duplicate zero-offset bones inside the real outermost bones;
      // driving the outermost bones moves all variants cleanly with ZERO detached/exploding limbs!
      bonesByName = {};
      boneRestQuats = {};
      obj.traverse((child) => {
        if (child.isBone && !bonesByName[child.name]) {
          bonesByName[child.name] = child;
          boneRestQuats[child.name] = child.quaternion.clone();
        }
      });
      obj.userData.outermostBones = bonesByName;
      obj.userData.boneRestQuats = boneRestQuats;
      const pBone = bonesByName['Hip'] || bonesByName['pelvis'];
      if (pBone) obj.userData.pelvisRestPos = pBone.position.clone();
    }

    // Show ONLY the active character mesh (hides other variants & Hat)
    obj.traverse((child) => {
      if (child.isMesh) {
        const isTarget = !targetName || child.name.toLowerCase() === targetName;
        child.visible = isTarget;
        if (isTarget) {
          child.material = createPSXMaterial(currentTexture || defaultTex);
          rigMeshes.push(child);
        }
      }
    });

    // Normalize scale & center so active character stands ~1.73m tall with feet at y=0
    obj.scale.setScalar(1.0);
    obj.position.set(0, 0, 0);
    obj.updateMatrixWorld(true);
    const rawBox = new THREE.Box3();
    for (const m of rigMeshes) rawBox.expandByObject(m);
    const rawSize = rawBox.getSize(new THREE.Vector3());
    const normScale = rawSize.y > 0.001 ? 1.73 / rawSize.y : 1.0;
    rigNormScale = normScale;
    obj.scale.setScalar(normScale);

    obj.updateMatrixWorld(true);
    const box = new THREE.Box3();
    for (const m of rigMeshes) box.expandByObject(m);
    const center = box.getCenter(new THREE.Vector3());
    obj.position.set(-center.x, -box.min.y, -center.z);
    rigRoot.updateMatrixWorld(true);

    // Precompute matching 0%-overlap Front/Back Atlas UVs on each active mesh in 24-deg A-pose
    const isPackRig = state.rigId !== 'male_casual';
    for (const m of rigMeshes) buildAtlasUVsForMesh(m, isPackRig);
    setRigUVMode(hasCustomPhotos);

    removeHairShell();
    if ($('selHairStyle').value !== 'none' && $('selHairStyle').value !== 'auto') {
      refreshHairMesh();
    }
    updateViewportResolution();
    updatePSXShaderUniforms();

    mixamo
      .init(bonesByName, rigRoot)
      .then((clips) => {
        if (hasCustomPhotos) {
          bakeTextureNow();
        } else {
          setStatus(`${info.rig_name} ready (${clips.length} Mixamo animations) — upload photos or click Play WASD`);
        }
      })
      .catch((err) => {
        console.error('Mixamo init error:', err);
        if (hasCustomPhotos) bakeTextureNow();
        else setStatus(`${info.rig_name} ready — upload front & back photos`);
      });
  };

  // Reuse already-loaded pack FBX when switching variants within Male or Female pack
  if (loadedPackUrl === info.fbx_url && loadedPackObj) {
    resetBonesToRest();
    activateMeshInPack(loadedPackObj);
    return;
  }

  // Otherwise load new pack FBX (e.g. Male Pack <-> Female Pack)
  if (rigRoot) {
    scene.remove(rigRoot);
    rigRoot = null;
  }
  loadedPackUrl = info.fbx_url;

  const fbxLoader = new FBXLoader();
  fbxLoader.load(
    info.fbx_url,
    (obj) => {
      loadedPackObj = obj;
      rigRoot = new THREE.Group();
      rigRoot.name = 'PSXME_Character';
      rigRoot.add(obj);
      scene.add(rigRoot);
      activateMeshInPack(obj);
    },
    undefined,
    (err) => {
      console.error('FBX load error:', err);
      setStatus(`Error loading ${info.rig_name}`);
    }
  );
}

$('selRigModel').addEventListener('change', (e) => {
  loadCharacterRig(e.target.value);
});

// ---------- Alignment Canvas Drawing & Interaction ----------
function drawAlignmentCanvas() {
  const cw = alignCanvas.width;
  const ch = alignCanvas.height;
  alignCtx.clearRect(0, 0, cw, ch);

  const sideData = state.photos[state.activeSide];
  if (sideData.img) {
    const img = sideData.img;
    const a = sideData.align;
    const baseScale = ch / img.naturalHeight;
    const sx = baseScale * a.scale * a.stretch_x;
    const sy = baseScale * a.scale;
    const drawW = img.naturalWidth * sx;
    const drawH = img.naturalHeight * sy;
    const cx = cw * (0.5 + a.offset_x);
    const cy = ch * (0.5 + a.offset_y);

    alignCtx.save();
    alignCtx.translate(cx, cy);
    if (a.flip_x) alignCtx.scale(-1, 1);
    alignCtx.drawImage(img, -drawW * 0.5, -drawH * 0.5, drawW, drawH);
    alignCtx.restore();
  }

  // Draw crisp rig silhouette guide on top
  const sil = state.silhouettes[state.activeSide];
  if (sil) {
    alignCtx.drawImage(sil, 0, 0, cw, ch);
  }
}

function syncAlignSliders() {
  const a = state.photos[state.activeSide].align;
  $('rngScale').value = a.scale.toFixed(2);
  $('valScale').textContent = a.scale.toFixed(2);
  $('rngStretch').value = a.stretch_x.toFixed(2);
  $('valStretch').textContent = a.stretch_x.toFixed(2);
  const pw = a.pose_warp ?? 0.75;
  $('rngPoseWarp').value = pw.toFixed(2);
  $('valPoseWarp').textContent = pw.toFixed(2);
  refreshRanges();
}

// Drag & wheel on alignment canvas
let isDragging = false;
let dragStart = { x: 0, y: 0, ox: 0, oy: 0 };

alignCanvas.addEventListener('pointerdown', (e) => {
  const sideData = state.photos[state.activeSide];
  if (!sideData.img) return;
  isDragging = true;
  alignCanvas.setPointerCapture(e.pointerId);
  dragStart = {
    x: e.clientX,
    y: e.clientY,
    ox: sideData.align.offset_x,
    oy: sideData.align.offset_y,
  };
});

alignCanvas.addEventListener('pointermove', (e) => {
  if (!isDragging) return;
  const rect = alignCanvas.getBoundingClientRect();
  const dx = (e.clientX - dragStart.x) / rect.width;
  const dy = (e.clientY - dragStart.y) / rect.height;
  const a = state.photos[state.activeSide].align;
  a.offset_x = Math.max(-0.85, Math.min(0.85, dragStart.ox + dx));
  a.offset_y = Math.max(-0.85, Math.min(0.85, dragStart.oy + dy));
  drawAlignmentCanvas();
});

alignCanvas.addEventListener('pointerup', () => {
  if (!isDragging) return;
  isDragging = false;
  scheduleBake();
});

alignCanvas.addEventListener(
  'wheel',
  (e) => {
    const sideData = state.photos[state.activeSide];
    if (!sideData.img) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.04 : 0.96;
    sideData.align.scale = Math.max(0.3, Math.min(2.8, sideData.align.scale * factor));
    syncAlignSliders();
    drawAlignmentCanvas();
    scheduleBake(180);
  },
  { passive: false }
);

// ---------- Photo Upload ----------
async function applyUploadedPhotoResult(side, labelName, data) {
  const img = await new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = reject;
    im.src = data.preview_url + '?t=' + Date.now();
  });

  state.photos[side].id = data.photo_id;
  state.photos[side].img = img;
  state.photos[side].align = { ...data.align };
  state.photos[side].autoAlign = { ...data.align };

  const dropEl = side === 'front' ? $('dropFront') : $('dropBack');
  const stateEl = side === 'front' ? $('frontState') : $('backState');
  dropEl.classList.add('has-photo');
  stateEl.textContent = data.pose_detected ? `${labelName} (AI pose)` : labelName;

  setActiveSide(side);
  btnBake.disabled = false;
  $('btnSaveGallery').disabled = false;
  $('btnGalSaveNew').disabled = false;
  await bakeTextureNow();
}

async function handlePhotoUpload(side, file) {
  if (!file) return;
  const cutoutModel = $('selCutoutModel').value;
  setStatus(`Processing ${side} photo (${chkRemoveBg.checked ? cutoutModel : 'direct'})...`);
  const fd = new FormData();
  fd.append('side', side);
  fd.append('remove_bg', chkRemoveBg.checked ? 'true' : 'false');
  fd.append('cutout_model', cutoutModel);
  fd.append('file', file);

  try {
    const res = await fetch('/api/photo/upload', { method: 'POST', body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Upload failed (${res.status})`);
    }
    const data = await res.json();
    await applyUploadedPhotoResult(side, file.name, data);
  } catch (err) {
    console.error(err);
    setStatus(`Error: ${err.message}`);
  }
}

async function handleBurstUpload(side, files) {
  if (!files || !files.length) return;
  const cutoutModel = $('selCutoutModel').value;
  setStatus(`Picking sharpest ${side} frame & cutting out (${cutoutModel})...`);
  const fd = new FormData();
  fd.append('side', side);
  fd.append('remove_bg', chkRemoveBg.checked ? 'true' : 'false');
  fd.append('cutout_model', cutoutModel);
  for (const f of files) {
    fd.append('files', f, f.name);
  }

  try {
    const res = await fetch('/api/camera/burst-upload', { method: 'POST', body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Burst upload failed (${res.status})`);
    }
    const data = await res.json();
    await applyUploadedPhotoResult(side, `camera_${side}.jpg`, data);
  } catch (err) {
    console.error(err);
    setStatus(`Error: ${err.message}`);
  }
}

function setupDropzone(side, dropId, inputId) {
  const dropEl = $(dropId);
  const inputEl = $(inputId);
  inputEl.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (file) handlePhotoUpload(side, file);
    inputEl.value = '';
  });
  dropEl.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropEl.classList.add('is-dragover');
  });
  dropEl.addEventListener('dragleave', () => dropEl.classList.remove('is-dragover'));
  dropEl.addEventListener('drop', (e) => {
    e.preventDefault();
    dropEl.classList.remove('is-dragover');
    const file = e.dataTransfer?.files?.[0];
    if (file) handlePhotoUpload(side, file);
  });
}

setupDropzone('front', 'dropFront', 'inputFront');
setupDropzone('back', 'dropBack', 'inputBack');

// Optional close-up face dropzone
{
  const dropFace = $('dropFace');
  const inputFace = $('inputFace');
  const uploadFace = async (file) => {
    if (!file) return;
    setStatus('Cropping & enhancing close-up face...');
    const fd = new FormData();
    fd.append('side', 'face');
    fd.append('file', file);
    try {
      const res = await fetch('/api/photo/upload', { method: 'POST', body: fd });
      if (!res.ok) throw new Error(`Face upload failed (${res.status})`);
      const data = await res.json();
      state.faceId = data.photo_id;
      delete state.faceViews.center;
      dropFace.classList.add('has-photo');
      $('faceState').textContent = file.name;
      if (state.photos.front.id || state.photos.back.id) {
        await bakeTextureNow();
      } else {
        setStatus('Face ready — now upload or capture front/back');
      }
    } catch (err) {
      console.error(err);
      setStatus(`Error: ${err.message}`);
    }
  };
  inputFace.addEventListener('change', (e) => {
    if (e.target.files?.[0]) uploadFace(e.target.files[0]);
    inputFace.value = '';
  });
  dropFace.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropFace.classList.add('is-dragover');
  });
  dropFace.addEventListener('dragleave', () => dropFace.classList.remove('is-dragover'));
  dropFace.addEventListener('drop', (e) => {
    e.preventDefault();
    dropFace.classList.remove('is-dragover');
    if (e.dataTransfer?.files?.[0]) uploadFace(e.dataTransfer.files[0]);
  });
}

function setActiveSide(side) {
  state.activeSide = side;
  document.querySelectorAll('.tab-btn[data-side]').forEach((btn) => {
    const active = btn.dataset.side === side;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  syncAlignSliders();
  drawAlignmentCanvas();
}

document.querySelectorAll('.tab-btn[data-side]').forEach((btn) => {
  btn.addEventListener('click', () => setActiveSide(btn.dataset.side));
});

// ---------- Bake PSX Texture ----------
function collectStyleParams() {
  return {
    tex_res: parseInt($('selTexRes').value, 10),
    color_bits: parseInt($('selColorBits').value, 10),
    dither_strength: parseFloat($('rngDither').value),
    palette_colors: parseInt($('selPalette').value, 10),
    contrast: parseFloat($('rngContrast').value),
    saturation: parseFloat($('rngSaturation').value),
    sharpen: parseFloat($('rngSharpen').value),
    seam_blend: parseFloat($('rngSeam').value),
    shadow_lift: parseFloat($('rngShadowLift').value),
    edge_inset: parseInt($('rngEdgeInset').value, 10),
    face_boost: parseFloat($('rngFaceBoost').value),
    face_restore: parseFloat($('rngRestore').value),
    ai_repair: $('chkRepair').checked,
    denoise: parseFloat($('rngDenoise').value),
  };
}

function scheduleBake(delayMs = 120) {
  if (!state.photos.front.id && !state.photos.back.id) return;
  clearTimeout(state.bakeTimer);
  state.bakeTimer = setTimeout(bakeTextureNow, delayMs);
}

async function bakeTextureNow() {
  clearTimeout(state.bakeTimer);
  state.bakeTimer = null;
  if (!state.photos.front.id && !state.photos.back.id) return;
  if (state.isBaking) {
    state.pendingBake = true;
    return;
  }
  state.isBaking = true;
  state.pendingBake = false;
  setStatus('Baking PSX UV texture...');

  const payload = {
    rig_id: state.rigId,
    front_id: state.photos.front.id,
    back_id: state.photos.back.id,
    face_id: state.faceId,
    face_views: state.faceViews,
    hair_style: $('selHairStyle').value,
    front_align: state.photos.front.align,
    back_align: state.photos.back.align,
    style: collectStyleParams(),
  };

  try {
    const t0 = performance.now();
    const localAI = payload.style.face_restore > 0 || payload.style.ai_repair;
    $('textureAiStatus').textContent = localAI ? 'Processing locally...' : 'Optional local AI. Restored details may change facial features.';
    const res = await fetch('/api/bake', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`Bake failed (${res.status})`);
    const blob = await res.blob();
    const img = new Image();
    img.src = URL.createObjectURL(blob);
    try {
      await img.decode();
    } finally {
      URL.revokeObjectURL(img.src);
    }
    if (payload.rig_id !== state.rigId || payload.front_id !== state.photos.front.id ||
        payload.back_id !== state.photos.back.id || state.pendingBake) return;
    const ms = Math.round(performance.now() - t0);

    if (state.bakedBlobUrl) URL.revokeObjectURL(state.bakedBlobUrl);
    state.bakedBlob = blob;
    state.bakedBlobUrl = URL.createObjectURL(blob);

    atlasPreview.src = state.bakedBlobUrl;
    atlasMode.textContent = `${payload.style.tex_res}px · ${payload.style.color_bits}b`;
    applyTextureToRig(img);
    const note = res.headers.get('X-Texture-AI');
    if (note) $('textureAiStatus').textContent = note;
    setStatus(`Baked PSX texture in ${ms}ms`);

    if ($('selHairStyle').value === 'auto' && !state.pendingBake) refreshHairMesh();
  } catch (err) {
    console.error(err);
    $('textureAiStatus').textContent = 'Bake failed';
    setStatus(`Bake error: ${err.message}`);
  } finally {
    state.isBaking = false;
    if (state.pendingBake) {
      state.pendingBake = false;
      bakeTextureNow();
    }
  }
}

btnBake.addEventListener('click', bakeTextureNow);

// ---------- Controls Wiring ----------
$('rngScale').addEventListener('input', (e) => {
  const v = parseFloat(e.target.value);
  state.photos[state.activeSide].align.scale = v;
  $('valScale').textContent = v.toFixed(2);
  drawAlignmentCanvas();
});
$('rngScale').addEventListener('change', () => scheduleBake(50));

$('rngStretch').addEventListener('input', (e) => {
  const v = parseFloat(e.target.value);
  state.photos[state.activeSide].align.stretch_x = v;
  $('valStretch').textContent = v.toFixed(2);
  drawAlignmentCanvas();
});
$('rngStretch').addEventListener('change', () => scheduleBake(50));

$('rngPoseWarp').addEventListener('input', (e) => {
  const v = parseFloat(e.target.value);
  state.photos[state.activeSide].align.pose_warp = v;
  $('valPoseWarp').textContent = v.toFixed(2);
});
$('rngPoseWarp').addEventListener('change', () => scheduleBake(50));

$('btnFlipX').addEventListener('click', () => {
  const a = state.photos[state.activeSide].align;
  a.flip_x = !a.flip_x;
  drawAlignmentCanvas();
  scheduleBake(40);
});

$('btnResetAlign').addEventListener('click', () => {
  const sideData = state.photos[state.activeSide];
  sideData.align = { ...sideData.autoAlign };
  syncAlignSliders();
  drawAlignmentCanvas();
  scheduleBake(40);
});

// Style sliders & selects
function syncRestoreLabel() {
  const strength = Number($('rngRestore').value);
  $('valRestore').textContent = strength ? strength.toFixed(2) : 'Off';
}
$('rngRestore').addEventListener('input', syncRestoreLabel);
$('rngRestore').addEventListener('change', () => scheduleBake(60));
$('chkRepair').addEventListener('change', () => scheduleBake(60));
const styleInputs = [
  ['rngDither', 'valDither'],
  ['rngContrast', 'valContrast'],
  ['rngSaturation', 'valSaturation'],
  ['rngSharpen', 'valSharpen'],
  ['rngFaceBoost', 'valFaceBoost'],
  ['rngShadowLift', 'valShadowLift'],
  ['rngDenoise', 'valDenoise'],
  ['rngSeam', 'valSeam'],
];
for (const [id, outId] of styleInputs) {
  $(id).addEventListener('input', (e) => {
    $(outId).textContent = parseFloat(e.target.value).toFixed(2);
  });
  $(id).addEventListener('change', () => scheduleBake(50));
}
$('rngEdgeInset').addEventListener('input', (e) => {
  $('valEdgeInset').textContent = `${e.target.value}px`;
});
$('rngEdgeInset').addEventListener('change', () => scheduleBake(50));
for (const selId of ['selTexRes', 'selColorBits', 'selPalette']) {
  $(selId).addEventListener('change', () => scheduleBake(40));
}

// Modular 3D Hairstyle Controls (works even before uploading photos!)
async function refreshHairMesh(sampleColor = false) {
  const revision = ++hairRevision;
  const originalColorRevision = colorRevision;
  const sel = $('selHairStyle').value;
  if (sel === 'none') {
    removeHairShell();
    return;
  }
  if (sel !== 'auto' && !sampleColor) {
    await loadModularHairGLB(`/assets/hairstyles/${sel}.glb`);
    return;
  }
  if (!state.photos.front.id && !state.photos.back.id) return;
  const payload = {
    rig_id: state.rigId,
    front_id: state.photos.front.id,
    back_id: state.photos.back.id,
    hair_style: 'auto',
    front_align: state.photos.front.align,
    back_align: state.photos.back.align,
  };
  try {
    const r = await fetch('/api/hair/fit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!r.ok) throw new Error(`Hair fit failed (${r.status})`);
    const profile = await r.json();
    if (revision !== hairRevision) return;
    if (sampleColor && originalColorRevision === colorRevision && profile.detected && profile.hair_color) hairState.manual = false;
    buildHairShellFromProfile(profile);
  } catch (err) {
    if (revision === hairRevision) setStatus(err.message);
  }
}
$('selHairStyle').addEventListener('change', () => refreshHairMesh());
$('inpHairColor').addEventListener('input', (e) => {
  const hex = e.target.value;
  $('valHairColor').textContent = hex;
  colorRevision++;
  hairState.manual = true;
  hairState.colorRgb = hexToRgb(hex);
  if (hairShellMesh) {
    if (hairShellTexture) hairShellTexture.dispose();
    hairShellTexture = createPSXHairTexture(hairState.colorRgb);
    hairShellMesh.material.map = hairShellTexture;
    hairShellMesh.material.needsUpdate = true;
  }
});
$('rngHairHeight').addEventListener('input', (e) => {
  hairState.heightScale = parseFloat(e.target.value);
  $('valHairHeight').textContent = `${hairState.heightScale.toFixed(2)}×`;
  updateHairShellTransform();
});
$('rngHairWidth').addEventListener('input', (e) => {
  hairState.widthScale = parseFloat(e.target.value);
  $('valHairWidth').textContent = `${hairState.widthScale.toFixed(2)}×`;
  updateHairShellTransform();
});
$('rngHairLength').addEventListener('input', (e) => {
  hairState.offsetY = parseFloat(e.target.value);
  $('valHairLength').textContent = `${hairState.offsetY >= 0 ? '+' : ''}${hairState.offsetY.toFixed(2)}m`;
  updateHairShellTransform();
});
$('btnAutoColor').addEventListener('click', () => {
  if (!state.photos.front.id && !state.photos.back.id) {
    setStatus('Upload a photo to sample hair color');
    return;
  }
  if ($('selHairStyle').value === 'none') {
    setStatus('Select a hairstyle before sampling color');
    return;
  }
  refreshHairMesh(true);
});
$('btnResetHair').addEventListener('click', () => {
  hairState.heightScale = 1.0;
  hairState.widthScale = 1.0;
  hairState.offsetY = 0.0;
  syncHairSliders();
  updateHairShellTransform();
});

// PSX Renderer Controls
$('selRenderRes').addEventListener('change', updateViewportResolution);
$('rngJitter').addEventListener('input', updatePSXShaderUniforms);
$('chkAffine').addEventListener('change', updatePSXShaderUniforms);
$('chkCrt').addEventListener('change', updatePSXShaderUniforms);

const eraPresets = {
  classic: { tex_res: 128, color_bits: 5, dither_strength: 1, face_boost: 0.65, viewport: 240, jitter: 200, affine: true, crt: true },
  hero: { tex_res: 256, color_bits: 5, dither_strength: 0.5, face_boost: 1, viewport: 240, jitter: 40, affine: true, crt: true },
  crisp: { tex_res: 256, color_bits: 8, dither_strength: 0, face_boost: 1, viewport: 0, jitter: 0, affine: false, crt: false },
};
function applyEra(key) {
  const preset = eraPresets[key];
  if (!preset) return;
  applySavedStyleControls({ ...preset, palette_colors: 0 });
  $('selRenderRes').value = String(preset.viewport);
  $('rngJitter').value = String(preset.jitter);
  $('chkAffine').checked = preset.affine;
  $('chkCrt').checked = preset.crt;
  updateViewportResolution();
  updatePSXShaderUniforms();
  scheduleBake();
  refreshRanges();
}

// Animation & Camera Presets
const eraButtons = document.querySelectorAll('[data-era]');
function syncPreset() {
  const style = collectStyleParams();
  for (const button of eraButtons) {
    const p = eraPresets[button.dataset.era];
    const matches = style.tex_res === p.tex_res && style.color_bits === p.color_bits &&
      style.dither_strength === p.dither_strength && style.face_boost === p.face_boost &&
      style.palette_colors === 0 && Number($('selRenderRes').value) === p.viewport &&
      Number($('rngJitter').value) === p.jitter && $('chkAffine').checked === p.affine && $('chkCrt').checked === p.crt;
    button.setAttribute('aria-pressed', String(matches));
  }
}
for (const button of eraButtons) button.addEventListener('click', () => {
  applyEra(button.dataset.era);
  syncPreset();
});
document.addEventListener('input', syncPreset);

document.querySelectorAll('[data-anim]').forEach((btn) => {
  btn.addEventListener('click', () => {
    if (playCtrl.active) setPlayMode(false);
    state.animMode = btn.dataset.anim;
    document.querySelectorAll('[data-anim]').forEach((b) =>
      b.classList.toggle('is-active', b === btn)
    );
    if (mixamo.ready && state.animMode !== 'apose' && state.animMode !== 'turntable') {
      mixamo.play(state.animMode, 0.14);
    }
  });
});

$('btnPlayMode').addEventListener('click', () => setPlayMode(!playCtrl.active));

window.addEventListener('keydown', (e) => {
  if (!playCtrl.active || $('exportDialog').open || !$('galleryModal').hidden || !$('boothModal').hidden) return;
  if (e.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
  if (e.code === 'Escape') {
    setPlayMode(false);
    return;
  }
  if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space'].includes(e.code)) {
    e.preventDefault();
  }
  if (e.code === 'Space' && playCtrl.onGround) {
    playCtrl.onGround = false;
    playCtrl.velY = 5.4;
    playCtrl.jumpTimer = 0.72;
  }
  playCtrl.keys.add(e.code);
});

window.addEventListener('keyup', (e) => {
  playCtrl.keys.delete(e.code);
});

const camPresets = {
  front: { pos: [0, 1.17, 3.16], target: [0, 0.86, 0] },
  back: { pos: [0, 1.17, -3.16], target: [0, 0.86, 0] },
  threequarter: { pos: [1.97, 1.17, 2.47], target: [0, 0.86, 0] },
  face: { pos: [0, 1.56, 0.95], target: [0, 1.52, 0] },
};

document.querySelectorAll('[data-cam]').forEach((btn) => {
  btn.addEventListener('click', () => {
    if (playCtrl.active) setPlayMode(false);
    const p = camPresets[btn.dataset.cam];
    if (!p) return;
    document.querySelectorAll('[data-cam]').forEach(peer => peer.setAttribute('aria-pressed', String(peer === btn)));
    camera.position.set(...p.pos);
    controls.target.set(...p.target);
    controls.update();
  });
});

// ---------- Exports: PNG, GLB, Turntable GIF, Screenshot ----------
function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$('btnExportPng').addEventListener('click', async () => {
  if (state.bakedBlob) {
    triggerDownload(state.bakedBlob, 'man_tex.png');
    setStatus('Downloaded man_tex.png');
    return;
  }
  try {
    const res = await fetch(state.rigInfo?.default_texture_url || '/assets/man_tex.png');
    if (!res.ok) throw new Error('Texture unavailable');
    const blob = await res.blob();
    const ext = blob.type === 'image/jpeg' ? 'jpg' : 'png';
    triggerDownload(blob, `${state.rigId}_texture.${ext}`);
    setStatus('Downloaded original rig texture');
  } catch (err) {
    setStatus(err.message);
  }
});

async function exportCharacter(mode) {
  if (!rigRoot || !loadedPackObj) return setStatus('Wait for the rig to load');
  if (state.bakeTimer || state.isBaking || state.pendingBake) return setStatus('Wait for the texture bake to finish');
  if (!currentTexture?.image) return setStatus('Wait for the model texture to load');
  const selection = $('selHairStyle').value;
  if (!['none', 'auto'].includes(selection) && !hairShellMesh) {
    return setStatus('Selected hairstyle is not loaded yet');
  }
  const buttons = [$('btnExportGlb'), $('btnExportMixamoFbx'), $('btnExportGodot')].filter(Boolean);
  buttons.forEach(button => button.disabled = true);
  try {
    setStatus(mode === 'mixamo-fbx' ? 'Converting to T-pose Mixamo FBX (RGBMocap)...' : 'Exporting skeleton and textures...');
    const copy = snapshotRig(rigRoot, boneRestQuats, loadedPackObj.userData.pelvisRestPos);
    const glb = await writeGLB(copy);
    if (mode === 'mixamo-fbx') {
      const fd = new FormData();
      fd.append('file', new Blob([glb], { type: 'model/gltf-binary' }), 'character.glb');
      const res = await fetch('/api/export/mixamo-fbx', { method: 'POST', body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || 'Mixamo FBX conversion failed');
      }
      const fbxBlob = await res.blob();
      triggerDownload(fbxBlob, 'psxme_mixamo_rgbmocap.fbx');
      setStatus('Exported psxme_mixamo_rgbmocap.fbx (T-pose Mixamo rig for RGBMocap)');
    } else {
      const bundle = mode === 'godot';
      const name = bundle ? 'psxme_godot.zip' : 'psxme_character.glb';
      const type = bundle ? 'application/zip' : 'model/gltf-binary';
      triggerDownload(new Blob([bundle ? godotBundle(glb) : glb], { type }), name);
      setStatus(`Exported ${name} without animation clips`);
    }
  } catch (err) {
    console.error(err);
    setStatus(`Export failed: ${err.message}`);
  } finally {
    buttons.forEach(button => button.disabled = false);
  }
}

$('btnExportGlb').addEventListener('click', () => exportCharacter('glb'));
$('btnExportMixamoFbx').addEventListener('click', () => exportCharacter('mixamo-fbx'));
$('btnExportGodot').addEventListener('click', () => exportCharacter('godot'));

$('btnExportShot').addEventListener('click', () => {
  renderer.render(scene, camera);
  glCanvas.toBlob((blob) => {
    if (blob) {
      triggerDownload(blob, 'psxme_render.png');
      setStatus('Saved PSX screenshot');
    }
  }, 'image/png');
});

$('btnExportGif').addEventListener('click', async () => {
  if (!rigRoot) return;
  const btn = $('btnExportGif');
  btn.disabled = true;
  setStatus('Rendering 24-frame PSX turntable GIF...');

  const prevAnim = state.animMode;
  const prevRotY = rigRoot.rotation.y;
  state.animMode = 'apose';
  resetBonesToRest();

  const frameCount = 24;
  const frames = [];
  for (let i = 0; i < frameCount; i++) {
    rigRoot.rotation.y = (i / frameCount) * Math.PI * 2;
    renderer.render(scene, camera);
    frames.push(glCanvas.toDataURL('image/png'));
  }

  rigRoot.rotation.y = prevRotY;
  state.animMode = prevAnim;

  try {
    const res = await fetch('/api/export/gif', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ frames, fps: 12 }),
    });
    if (!res.ok) throw new Error(`GIF export failed (${res.status})`);
    const gifBlob = await res.blob();
    triggerDownload(gifBlob, 'psxme_turntable.gif');
    setStatus('Exported psxme_turntable.gif');
  } catch (err) {
    console.error(err);
    setStatus(`GIF error: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
});

// ---------- Guided AI Webcam Auto-Capture Booth ----------
const boothModal = $('boothModal');
const boothVideo = $('boothVideo');
const boothOverlay = $('boothOverlay');
const boothCtx = boothOverlay.getContext('2d');
const boothGuidance = $('boothGuidance');
const boothMetrics = $('boothMetrics');
const boothCountdown = $('boothCountdown');
const boothFlash = $('boothFlash');

const FACE_ANGLES = ['left', 'right'];

const booth = {
  open: false,
  stream: null,
  side: 'front',
  faceAngleIdx: 0,
  capturedFaceAngles: new Set(),
  sessionId: 'cam_' + Math.random().toString(36).slice(2, 9),
  busy: false,
  timer: null,
  readySince: null,
  lastBeepSec: null,
  cooldownUntil: 0,
  capturedSides: new Set(),
  probeCanvas: document.createElement('canvas'),
};

function currentBoothTargetSide() {
  if (booth.side === 'face') {
    const angle = FACE_ANGLES[booth.faceAngleIdx] || 'left';
    return `face_${angle}`;
  }
  return booth.side;
}

function playBeep(freq = 660, durationMs = 110) {
  if (!$('chkBoothSound').checked) return;
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!booth.audioCtx) booth.audioCtx = new AudioCtx();
    const osc = booth.audioCtx.createOscillator();
    const gain = booth.audioCtx.createGain();
    osc.type = 'sine';
    osc.frequency.value = freq;
    gain.gain.value = 0.12;
    osc.connect(gain);
    gain.connect(booth.audioCtx.destination);
    osc.start();
    osc.stop(booth.audioCtx.currentTime + durationMs / 1000);
  } catch {
    // Ignore audio errors when autoplay policy blocks before gesture
  }
}

function setBoothSide(side) {
  booth.side = side;
  booth.readySince = null;
  booth.lastBeepSec = null;
  boothCountdown.hidden = true;
  if (side === 'face') {
    booth.faceAngleIdx = 0;
    booth.capturedFaceAngles.clear();
  }
  document.querySelectorAll('[data-booth-side]').forEach((btn) => {
    btn.classList.toggle('is-active', btn.dataset.boothSide === side);
  });

  // Update checklist labels for body vs FaceID multi-angle mode
  const isFace = side === 'face';
  const labels = isFace
    ? {
        full_body: 'Head centered in ring',
        facing: 'Target side angle (Turn Left / Turn Right)',
        pose: 'Head level',
        quality: 'Sharpness & lighting',
        stillness: 'Holding still',
      }
    : {
        full_body: 'Full body in silhouette',
        facing: 'Facing direction',
        pose: 'Level shoulders & A-pose',
        quality: 'Sharpness & lighting',
        stillness: 'Holding still',
      };
  for (const [k, text] of Object.entries(labels)) {
    const li = document.querySelector(`[data-check="${k}"]`);
    if (li) {
      li.textContent = text;
      li.classList.remove('is-pass');
    }
  }
}

document.querySelectorAll('[data-booth-side]').forEach((btn) => {
  btn.addEventListener('click', () => setBoothSide(btn.dataset.boothSide));
});

async function openBooth(initialSide = 'front') {
  boothModal.hidden = false;
  booth.open = true;
  booth.capturedSides.clear();
  setBoothSide(initialSide);
  boothGuidance.textContent = 'Requesting camera access...';
  boothGuidance.classList.remove('is-ready');

  try {
    booth.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      audio: false,
    });
    boothVideo.srcObject = booth.stream;
    await boothVideo.play();
    boothGuidance.textContent =
      initialSide === 'face'
        ? 'Turn your head LEFT to scan your right cheek & ear'
        : 'Step into frame so your full body fits the outline';
    booth.timer = setInterval(pollBoothFrame, 130);
  } catch (err) {
    console.error('Camera error:', err);
    boothGuidance.textContent = `Camera unavailable: ${err.message}`;
  }
}

function closeBooth() {
  booth.open = false;
  boothModal.hidden = true;
  clearInterval(booth.timer);
  booth.timer = null;
  booth.readySince = null;
  boothCountdown.hidden = true;
  if (booth.stream) {
    booth.stream.getTracks().forEach((t) => t.stop());
    booth.stream = null;
  }
  boothVideo.srcObject = null;
}

function drawBoothOverlay(analysis) {
  const rect = boothVideo.getBoundingClientRect();
  const ow = Math.max(1, Math.floor(rect.width));
  const oh = Math.max(1, Math.floor(rect.height));
  if (boothOverlay.width !== ow || boothOverlay.height !== oh) {
    boothOverlay.width = ow;
    boothOverlay.height = oh;
  }
  boothCtx.clearRect(0, 0, ow, oh);

  // Compute letterboxed video display rect inside container
  const vw = boothVideo.videoWidth || 1280;
  const vh = boothVideo.videoHeight || 720;
  const vAspect = vw / vh;
  const oAspect = ow / oh;
  let drawW = ow;
  let drawH = oh;
  let offX = 0;
  let offY = 0;
  if (vAspect > oAspect) {
    drawH = ow / vAspect;
    offY = (oh - drawH) * 0.5;
  } else {
    drawW = oh * vAspect;
    offX = (ow - drawW) * 0.5;
  }

  // In Side Scan mode, draw a 2-arc Left/Right profile ring + live keypoints
  if (booth.side === 'face') {
    const cx = offX + drawW * 0.5;
    const cy = offY + drawH * 0.48;
    const rx = drawH * 0.22;
    const ry = drawH * 0.30;
    const activeAngle = FACE_ANGLES[booth.faceAngleIdx] || 'left';

    const arcs = [
      { key: 'left', start: Math.PI * 0.62, end: Math.PI * 1.38, label: 'LEFT' },
      { key: 'right', start: -Math.PI * 0.38, end: Math.PI * 0.38, label: 'RIGHT' },
    ];

    boothCtx.save();
    for (const seg of arcs) {
      const done = booth.capturedFaceAngles.has(seg.key);
      const isCur = seg.key === activeAngle;
      boothCtx.beginPath();
      boothCtx.ellipse(cx, cy, rx, ry, 0, seg.start, seg.end);
      boothCtx.lineWidth = isCur ? 6 : 4;
      boothCtx.strokeStyle = done ? '#39e5b6' : isCur ? (analysis?.ready ? '#39e5b6' : '#f5b942') : '#3c465b';
      boothCtx.stroke();
    }

    const doneCount = booth.capturedFaceAngles.size;
    boothCtx.font = '600 13px "JetBrains Mono", monospace';
    boothCtx.textAlign = 'center';
    boothCtx.fillStyle = '#edf0f5';
    boothCtx.fillText(`SIDE SCAN ${doneCount}/2 · TURN ${activeAngle.toUpperCase()}`, cx, cy - ry - 14);
    boothCtx.restore();

    if (analysis && analysis.detected && analysis.keypoints) {
      boothCtx.fillStyle = analysis.ready ? '#39e5b6' : '#f5b942';
      for (const kp of analysis.keypoints) {
        boothCtx.beginPath();
        boothCtx.arc(offX + (1 - kp.x) * drawW, offY + kp.y * drawH, 4, 0, Math.PI * 2);
        boothCtx.fill();
      }
    }
    return;
  }

  // Draw translucent rig silhouette centered in the video frame
  const sil = state.silhouettes[booth.side];
  if (sil) {
    const silH = drawH * 0.92;
    const silW = silH * (sil.naturalWidth / sil.naturalHeight);
    boothCtx.save();
    boothCtx.globalAlpha = 0.72;
    boothCtx.drawImage(sil, offX + (drawW - silW) * 0.5, offY + (drawH - silH) * 0.5, silW, silH);
    boothCtx.restore();
  }

  if (!analysis || !analysis.detected) return;

  // Draw mirrored pose skeleton so it aligns with mirrored video preview
  const color = analysis.ready ? '#39e5b6' : '#f5b942';
  const lms = analysis.landmarks || {};
  boothCtx.strokeStyle = color;
  boothCtx.fillStyle = color;
  boothCtx.lineWidth = 3;

  for (const [a, b] of analysis.edges || []) {
    const pa = lms[String(a)];
    const pb = lms[String(b)];
    if (!pa || !pb || pa.v < 0.35 || pb.v < 0.35) continue;
    boothCtx.beginPath();
    boothCtx.moveTo(offX + (1 - pa.x) * drawW, offY + pa.y * drawH);
    boothCtx.lineTo(offX + (1 - pb.x) * drawW, offY + pb.y * drawH);
    boothCtx.stroke();
  }

  for (const p of Object.values(lms)) {
    if (p.v < 0.35) continue;
    boothCtx.beginPath();
    boothCtx.arc(offX + (1 - p.x) * drawW, offY + p.y * drawH, 5, 0, Math.PI * 2);
    boothCtx.fill();
  }
}

async function captureBoothPhoto() {
  const vw = boothVideo.videoWidth;
  const vh = boothVideo.videoHeight;
  if (!vw || !vh) return;

  const side = booth.side;
  const targetSide = currentBoothTargetSide();
  const isFace = side === 'face';
  booth.readySince = null;
  boothCountdown.hidden = true;
  booth.cooldownUntil = performance.now() + (isFace ? 1100 : 3000);
  boothGuidance.textContent = isFace
    ? `Capturing sharp ${FACE_ANGLES[booth.faceAngleIdx]} angle...`
    : 'Capturing 5-frame sharpness burst...';

  // Capture full-res sharpness burst (3 frames for fast FaceID angles, 5 frames for full body)
  const snapCanvas = document.createElement('canvas');
  snapCanvas.width = vw;
  snapCanvas.height = vh;
  const snapCtx = snapCanvas.getContext('2d');

  const burstCount = isFace ? 3 : 5;
  const burstFiles = [];
  for (let i = 0; i < burstCount; i++) {
    snapCtx.drawImage(boothVideo, 0, 0, vw, vh);
    const blob = await new Promise((resolve) => snapCanvas.toBlob(resolve, 'image/jpeg', 0.95));
    if (blob) {
      burstFiles.push(new File([blob], `camera_${targetSide}_${i}.jpg`, { type: 'image/jpeg' }));
    }
    if (i < burstCount - 1) await new Promise((r) => setTimeout(r, 60));
  }

  // Flash & shutter chime
  boothFlash.classList.add('is-flashing');
  playBeep(isFace ? 880 + booth.faceAngleIdx * 110 : 1040, 140);
  setTimeout(() => boothFlash.classList.remove('is-flashing'), 120);

  if (isFace) {
    const angle = FACE_ANGLES[booth.faceAngleIdx];
    booth.capturedFaceAngles.add(angle);

    const fd = new FormData();
    fd.append('side', targetSide);
    for (const f of burstFiles) fd.append('files', f, f.name);
    setStatus(`Uploading ${angle} face angle...`);

    fetch('/api/camera/burst-upload', { method: 'POST', body: fd })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`Face burst failed (${r.status})`))))
      .then((data) => {
        state.faceViews[angle] = data.photo_id;
        if (angle === 'center') state.faceId = null;
        $('dropFace').classList.add('has-photo');
        const sideCount = ['left', 'right'].filter((k) => state.faceViews[k]).length;
        $('faceState').textContent = `${sideCount}/2 side angles`;
        if (state.photos.front.id || state.photos.back.id) {
          return bakeTextureNow();
        }
        setStatus(`Saved ${angle} side scan (${sideCount}/2)`);
      })
      .catch((err) => {
        console.error(err);
        setStatus(`Error: ${err.message}`);
      });

    if (booth.faceAngleIdx < FACE_ANGLES.length - 1) {
      booth.faceAngleIdx += 1;
      const nextAngle = FACE_ANGLES[booth.faceAngleIdx];
      const nextPrompts = {
        left: 'Nice! Now turn your head LEFT (show right cheek & ear)',
        right: 'Great! Now turn your head RIGHT (show left cheek & ear)',
        up: 'Almost done! Tilt your chin slightly UP',
      };
      boothGuidance.textContent = nextPrompts[nextAngle] || `Next: ${nextAngle}`;
      boothGuidance.classList.remove('is-ready');
      return;
    }

    booth.capturedSides.add('face');
    closeBooth();
    return;
  }

  booth.capturedSides.add(side);
  handleBurstUpload(side, burstFiles);

  if (side === 'front' && !booth.capturedSides.has('back')) {
    setBoothSide('back');
    boothGuidance.textContent = 'Front A-pose captured! Turn around in an A-pose for back photo...';
    boothGuidance.classList.remove('is-ready');
  } else {
    closeBooth();
  }
}

async function pollBoothFrame() {
  if (!booth.open || booth.busy || boothVideo.readyState < 2) return;
  booth.busy = true;

  try {
    const pw = 320;
    const ph = Math.max(180, Math.round((boothVideo.videoHeight / boothVideo.videoWidth) * pw));
    booth.probeCanvas.width = pw;
    booth.probeCanvas.height = ph;
    booth.probeCanvas.getContext('2d').drawImage(boothVideo, 0, 0, pw, ph);

    const blob = await new Promise((resolve) => booth.probeCanvas.toBlob(resolve, 'image/jpeg', 0.72));
    if (!blob || !booth.open) return;

    const fd = new FormData();
    fd.append('target_side', currentBoothTargetSide());
    fd.append('session_id', booth.sessionId);
    fd.append('file', blob, 'probe.jpg');

    const res = await fetch('/api/camera/analyze', { method: 'POST', body: fd });
    if (!res.ok) return;
    const data = await res.json();

    drawBoothOverlay(data);

    // Update quality check pills
    for (const [key, passed] of Object.entries(data.checks || {})) {
      const li = document.querySelector(`[data-check="${key}"]`);
      if (li) li.classList.toggle('is-pass', Boolean(passed));
    }
    if (data.metrics) {
      boothMetrics.textContent = `Sharpness: ${data.metrics.sharpness} · Light: ${data.metrics.brightness} · Score: ${data.score}%`;
    }

    const now = performance.now();
    if (now < booth.cooldownUntil) {
      return;
    }

    boothGuidance.textContent = data.guidance;
    boothGuidance.classList.toggle('is-ready', Boolean(data.ready));

    if (data.ready && $('chkAutoSnap').checked) {
      if (!booth.readySince) {
        booth.readySince = now;
        booth.lastBeepSec = null;
      }
      const elapsed = now - booth.readySince;
      const holdMs = booth.side === 'face' ? 750 : 1800;
      const stepMs = booth.side === 'face' ? 375 : 600;
      const remainSec = Math.ceil((holdMs - elapsed) / stepMs);
      if (remainSec > 0) {
        boothCountdown.hidden = false;
        boothCountdown.textContent = String(remainSec);
        if (booth.lastBeepSec !== remainSec) {
          booth.lastBeepSec = remainSec;
          playBeep(660, 80);
        }
      } else {
        await captureBoothPhoto();
      }
    } else {
      booth.readySince = null;
      booth.lastBeepSec = null;
      boothCountdown.hidden = true;
    }
  } catch (err) {
    console.error('Booth analyze error:', err);
  } finally {
    booth.busy = false;
  }
}

$('btnOpenBooth').addEventListener('click', () => openBooth('front'));
$('btnFaceCam').addEventListener('click', () => openBooth('face'));
$('btnCloseBooth').addEventListener('click', closeBooth);
$('btnManualSnap').addEventListener('click', captureBoothPhoto);

// ---------- Saved Scans Gallery (Male / Female) ----------
const galleryModal = $('galleryModal');
const galleryGrid = $('galleryGrid');

function setGalleryTab(gender) {
  state.galleryGender = gender === 'female' ? 'female' : 'male';
  document.querySelectorAll('[data-gal-gender]').forEach((btn) => {
    const active = btn.dataset.galGender === state.galleryGender;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  refreshGallery();
}

document.querySelectorAll('[data-gal-gender]').forEach((btn) => {
  btn.addEventListener('click', () => setGalleryTab(btn.dataset.galGender));
});

async function refreshGalleryCounts() {
  try {
    const res = await fetch('/api/gallery');
    if (!res.ok) return;
    const data = await res.json();
    $('galleryCount').textContent = String(data.counts.total);
    $('galMaleCount').textContent = String(data.counts.male);
    $('galFemaleCount').textContent = String(data.counts.female);
  } catch {
    // ignore
  }
}

async function refreshGallery() {
  const res = await fetch(`/api/gallery?gender=${state.galleryGender}`);
  if (!res.ok) return;
  const data = await res.json();
  $('galleryCount').textContent = String(data.counts.total);
  $('galMaleCount').textContent = String(data.counts.male);
  $('galFemaleCount').textContent = String(data.counts.female);

  const hasPhotos = Boolean(state.photos.front.id || state.photos.back.id);
  $('btnGalSaveNew').disabled = !hasPhotos;
  $('btnGalUpdateActive').hidden = !(hasPhotos && state.activeScanId);

  if (!data.items.length) {
    galleryGrid.innerHTML = `<div class="gallery-empty">No saved ${state.galleryGender} scans yet. Capture or upload photos and click Save Current.</div>`;
    return;
  }

  galleryGrid.innerHTML = '';
  for (const item of data.items) {
    const card = document.createElement('div');
    card.className = 'scan-card' + (item.id === state.activeScanId ? ' is-active-scan' : '');

    const img = document.createElement('img');
    img.className = 'scan-thumb';
    img.src = item.thumb_url;
    img.alt = item.name;

    const body = document.createElement('div');
    body.className = 'scan-body';

    const title = document.createElement('div');
    title.className = 'scan-title';
    title.textContent = item.name;
    title.title = item.name;

    const meta = document.createElement('div');
    meta.className = 'scan-meta';
    const dt = new Date((item.updated_at || item.created_at) * 1000);
    meta.innerHTML = `<span>${item.rig_id.replace('_', ' ')}</span><span>${dt.toLocaleDateString()}</span>`;

    const actions = document.createElement('div');
    actions.className = 'scan-actions';

    const btnLoad = document.createElement('button');
    btnLoad.className = 'btn btn-primary';
    btnLoad.type = 'button';
    btnLoad.textContent = 'Load';
    btnLoad.addEventListener('click', () => loadScanFromGallery(item.id));

    const btnRename = document.createElement('button');
    btnRename.className = 'btn btn-ghost';
    btnRename.type = 'button';
    btnRename.textContent = 'Rename';
    btnRename.addEventListener('click', async () => {
      const next = prompt('Rename scan:', item.name);
      if (!next || !next.trim()) return;
      await fetch(`/api/gallery/${item.id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: next.trim() }),
      });
      if (state.activeScanId === item.id) state.activeScanName = next.trim();
      refreshGallery();
    });

    const btnDel = document.createElement('button');
    btnDel.className = 'btn btn-danger';
    btnDel.type = 'button';
    btnDel.textContent = 'Delete';
    btnDel.addEventListener('click', async () => {
      if (!confirm(`Delete "${item.name}" from gallery?`)) return;
      await fetch(`/api/gallery/${item.id}`, { method: 'DELETE' });
      if (state.activeScanId === item.id) {
        state.activeScanId = null;
        state.activeScanName = null;
      }
      refreshGallery();
    });

    actions.append(btnLoad, btnRename, btnDel);
    body.append(title, meta, actions);
    card.append(img, body);
    galleryGrid.appendChild(card);
  }
}

async function saveCurrentToGallery(overwriteActive = false) {
  if (!state.photos.front.id && !state.photos.back.id) return;
  const gender = $('selScanGender').value || (state.rigId.startsWith('female') ? 'female' : 'male');
  const rawName = $('inpScanName').value.trim();
  const name = rawName || (overwriteActive && state.activeScanName) || `${state.rigInfo?.rig_name || state.rigId} Scan`;

  // Capture crisp thumbnail directly from the live PSX 3D viewport
  renderer.render(scene, camera);
  const thumbDataUrl = glCanvas.toDataURL('image/png');

  setStatus('Saving scan to gallery...');
  const payload = {
    scan_id: overwriteActive ? state.activeScanId : null,
    name,
    gender,
    rig_id: state.rigId,
    front_id: state.photos.front.id,
    back_id: state.photos.back.id,
    face_id: state.faceId,
    face_views: state.faceViews,
    front_align: state.photos.front.align,
    back_align: state.photos.back.align,
    style: collectStyleParams(),
    hair_style: $('selHairStyle').value,
    hair_settings: {
      color: rgbToHex(hairState.colorRgb),
      manual: hairState.manual,
      height: hairState.heightScale,
      width: hairState.widthScale,
      offset: hairState.offsetY,
    },
    thumb_data_url: thumbDataUrl,
  };

  try {
    const res = await fetch('/api/gallery/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (res.status === 409) throw new Error((await res.json()).detail);
    if (!res.ok) throw new Error(`Save failed (${res.status})`);
    const saved = await res.json();
    state.activeScanId = saved.id;
    state.activeScanName = saved.name;
    $('inpScanName').value = saved.name;
    setStatus(`Saved "${saved.name}" to ${saved.gender} gallery`);
    setGalleryTab(saved.gender);
  } catch (err) {
    console.error(err);
    setStatus(`Save error: ${err.message}`);
  }
}

function applySavedStyleControls(s, hairStyle) {
  if (!s) return;
  if (s.tex_res != null) $('selTexRes').value = String(s.tex_res);
  if (s.color_bits != null) $('selColorBits').value = String(s.color_bits);
  if (s.palette_colors != null) $('selPalette').value = String(s.palette_colors);
  const map = [
    ['dither_strength', 'rngDither', 'valDither'],
    ['contrast', 'rngContrast', 'valContrast'],
    ['saturation', 'rngSaturation', 'valSaturation'],
    ['sharpen', 'rngSharpen', 'valSharpen'],
    ['face_boost', 'rngFaceBoost', 'valFaceBoost'],
    ['shadow_lift', 'rngShadowLift', 'valShadowLift'],
    ['denoise', 'rngDenoise', 'valDenoise'],
    ['seam_blend', 'rngSeam', 'valSeam'],
  ];
  for (const [key, rngId, outId] of map) {
    if (s[key] != null) {
      $(rngId).value = String(s[key]);
      $(outId).textContent = parseFloat(s[key]).toFixed(2);
    }
  }
  if (s.edge_inset != null) {
    $('rngEdgeInset').value = String(s.edge_inset);
    $('valEdgeInset').textContent = `${s.edge_inset}px`;
  }
  if (hairStyle) $('selHairStyle').value = hairStyle;
}

async function loadScanFromGallery(scanId) {
  setStatus('Loading saved scan...');
  try {
    const res = await fetch(`/api/gallery/${scanId}/load`, { method: 'POST' });
    if (!res.ok) throw new Error(`Load failed (${res.status})`);
    const data = await res.json();
    const meta = data.meta;

    const loadImg = (url) =>
      url
        ? new Promise((resolve, reject) => {
            const im = new Image();
            im.onload = () => resolve(im);
            im.onerror = reject;
            im.src = url + '?t=' + Date.now();
          })
        : Promise.resolve(null);

    const [fImg, bImg] = await Promise.all([
      loadImg(data.front_preview_url),
      loadImg(data.back_preview_url),
    ]);

    state.activeScanId = meta.id;
    state.activeScanName = meta.name;
    state.photos.front = {
      id: data.front_id,
      img: fImg,
      align: { ...defaultAlign(), ...(meta.front_align || {}) },
      autoAlign: { ...defaultAlign(), ...(meta.front_align || {}) },
    };
    state.photos.back = {
      id: data.back_id,
      img: bImg,
      align: { ...defaultAlign(), ...(meta.back_align || {}) },
      autoAlign: { ...defaultAlign(), ...(meta.back_align || {}) },
    };
    state.faceId = data.face_id || null;
    state.faceViews = data.face_views || {};

    $('dropFront').classList.toggle('has-photo', Boolean(data.front_id));
    $('frontState').textContent = data.front_id ? `${meta.name} (front)` : 'Drop or browse';
    $('dropBack').classList.toggle('has-photo', Boolean(data.back_id));
    $('backState').textContent = data.back_id ? `${meta.name} (back)` : 'Drop or browse';

    removeHairShell();
    const hair = meta.hair_settings;
    hairState.manual = hair?.manual ?? false;
    hairState.heightScale = hair?.height ?? 1;
    hairState.widthScale = hair?.width ?? 1;
    hairState.offsetY = hair?.offset ?? 0;
    const color = hair?.color ?? '#30241c';
    hairState.colorRgb = hexToRgb(color);
    $('inpHairColor').value = color;
    $('valHairColor').textContent = color;
    syncHairSliders();
    $('rngRestore').value = String(meta.style?.face_restore ?? 0);
    $('chkRepair').checked = Boolean(meta.style?.ai_repair);
    syncRestoreLabel();
    applySavedStyleControls(meta.style, meta.hair_style);
    syncPreset();
    refreshRanges();
    btnBake.disabled = false;
    $('btnSaveGallery').disabled = false;
    $('btnGalSaveNew').disabled = false;

    galleryModal.hidden = true;

    // Switch rig if needed, then bake
    const targetRig = meta.rig_id || 'male_1';
    $('selRigModel').value = targetRig;
    setActiveSide(data.front_id ? 'front' : 'back');
    await loadCharacterRig(targetRig);
    setStatus(`Loaded "${meta.name}" — ready to edit, play WASD, or export`);
  } catch (err) {
    console.error(err);
    setStatus(`Load error: ${err.message}`);
  }
}

function openGalleryModal() {
  const defaultGender = state.rigId.startsWith('female') ? 'female' : 'male';
  $('selScanGender').value = defaultGender;
  if (state.activeScanName) $('inpScanName').value = state.activeScanName;
  galleryModal.hidden = false;
  setGalleryTab(defaultGender);
}

$('btnOpenGallery').addEventListener('click', openGalleryModal);
$('btnSaveGallery').addEventListener('click', openGalleryModal);
$('btnCloseGallery').addEventListener('click', () => {
  galleryModal.hidden = true;
});
$('btnGalSaveNew').addEventListener('click', () => saveCurrentToGallery(false));
$('btnGalUpdateActive').addEventListener('click', () => saveCurrentToGallery(true));

setupStudio();
new ResizeObserver(updateViewportResolution).observe(viewportFrame);
window.addEventListener('resize', updateViewportResolution);

// Boot
loadCharacterRig(state.rigId);
refreshGalleryCounts();
animate();
