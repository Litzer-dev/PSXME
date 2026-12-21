import * as THREE from 'three';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';

// ---------- State ----------
const state = {
  activeSide: 'front',
  rigInfo: null,
  silhouettes: { front: null, back: null },
  photos: {
    front: { id: null, img: null, align: defaultAlign(), autoAlign: defaultAlign() },
    back: { id: null, img: null, align: defaultAlign(), autoAlign: defaultAlign() },
  },
  bakedBlobUrl: null,
  bakedBlob: null,
  animMode: 'idle',
  isBaking: false,
  bakeTimer: null,
};

function defaultAlign() {
  return { scale: 1.0, offset_x: 0.0, offset_y: 0.0, stretch_x: 1.0, flip_x: false };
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
camera.position.set(0.0, 1.05, 2.75);

const controls = new OrbitControls(camera, glCanvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 0.92, 0);
controls.minDistance = 0.7;
controls.maxDistance = 6.5;
controls.update();

// Classic PSX-style simple vertex-friendly lighting
const hemiLight = new THREE.HemisphereLight(0xdfe8ff, 0x262c3a, 1.05);
scene.add(hemiLight);
const keyLight = new THREE.DirectionalLight(0xfff4e0, 1.15);
keyLight.position.set(1.8, 2.8, 2.5);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0x52c8ff, 0.35);
rimLight.position.set(-2.0, 1.6, -2.2);
scene.add(rimLight);

// Subtle retro grid floor
const gridHelper = new THREE.GridHelper(4.0, 16, 0x39e5b6, 0x232a38);
gridHelper.position.y = 0;
scene.add(gridHelper);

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
      vPsxW = max(gl_Position.w, 0.0001);`
    );

    shader.vertexShader = shader.vertexShader.replace(
      '#include <uv_vertex>',
      `#include <uv_vertex>
      #ifdef USE_MAP
        if (uUseAffine > 0.5) {
          vMapUv *= max(gl_Position.w, 0.0001);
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

function applyTextureToRig(url) {
  const loader = new THREE.TextureLoader();
  loader.load(url, (tex) => {
    configurePSXTexture(tex);
    if (currentTexture) currentTexture.dispose();
    currentTexture = tex;
    for (const mesh of rigMeshes) {
      if (Array.isArray(mesh.material)) {
        mesh.material.forEach((m) => {
          m.map = tex;
          m.needsUpdate = true;
        });
      } else {
        mesh.material.map = tex;
        mesh.material.needsUpdate = true;
      }
    }
  });
}

function updateViewportResolution() {
  const rect = viewportFrame.getBoundingClientRect();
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

function updateAnimation(t) {
  if (!rigRoot) return;
  resetBonesToRest();

  if (state.animMode === 'turntable') {
    rigRoot.rotation.y = t * 0.85;
    applyBoneEulerDelta('chest', Math.sin(t * 2.0) * 0.025, 0, 0);
    return;
  }

  rigRoot.rotation.y = 0;

  if (state.animMode === 'apose') {
    return;
  }

  if (state.animMode === 'idle') {
    const breath = Math.sin(t * 2.1);
    const sway = Math.sin(t * 1.05);
    applyBoneEulerDelta('spine', breath * 0.02, sway * 0.03, 0);
    applyBoneEulerDelta('chest', breath * 0.025, 0, 0);
    applyBoneEulerDelta('head', Math.sin(t * 0.9) * 0.04, Math.sin(t * 0.65) * 0.12, 0);
    applyBoneEulerDelta('upper_arm_left', 0.04 * breath, 0, -0.05);
    applyBoneEulerDelta('upper_arm_right', -0.04 * breath, 0, 0.05);
    return;
  }

  if (state.animMode === 'walk') {
    const w = t * 5.2;
    const s = Math.sin(w);
    const c = Math.cos(w);
    applyBoneEulerDelta('pelvis', 0.04, s * 0.08, c * 0.03);
    applyBoneEulerDelta('spine', 0.03, -s * 0.07, 0);
    applyBoneEulerDelta('head', -0.04, -s * 0.04, 0);

    applyBoneEulerDelta('thigh_left', s * 0.42, 0, 0);
    applyBoneEulerDelta('shin.L', Math.max(0, -c) * 0.55, 0, 0);
    applyBoneEulerDelta('thigh_right', -s * 0.42, 0, 0);
    applyBoneEulerDelta('shin.R', Math.max(0, c) * 0.55, 0, 0);

    applyBoneEulerDelta('upper_arm_left', -s * 0.34, 0, -0.06);
    applyBoneEulerDelta('forearm_left', -0.22 - Math.max(0, s) * 0.2, 0, 0);
    applyBoneEulerDelta('upper_arm_right', s * 0.34, 0, 0.06);
    applyBoneEulerDelta('forearm_right', -0.22 - Math.max(0, -s) * 0.2, 0, 0);
  }
}

function animate() {
  requestAnimationFrame(animate);
  const t = clock.getElapsedTime();
  updateAnimation(t);
  controls.update();
  renderer.render(scene, camera);
}

// ---------- Load Rig FBX ----------
async function initRig() {
  const info = await fetch('/api/rig/info').then((r) => r.json());
  state.rigInfo = info;
  hudRig.textContent = `${info.vertices} verts · ${info.triangles} tris`;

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

  // Load default texture + FBX model
  const defaultTex = configurePSXTexture(new THREE.TextureLoader().load(info.default_texture_url));
  currentTexture = defaultTex;

  const fbxLoader = new FBXLoader();
  fbxLoader.load(
    info.fbx_url,
    (obj) => {
      // Normalize scale so character stands ~1.73m tall with feet at y=0
      const rawBox = new THREE.Box3().setFromObject(obj);
      const rawSize = rawBox.getSize(new THREE.Vector3());
      const normScale = rawSize.y > 0.001 ? 1.73 / rawSize.y : 1.0;
      obj.scale.setScalar(normScale);

      obj.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(obj);
      const center = box.getCenter(new THREE.Vector3());
      obj.position.set(-center.x, -box.min.y, -center.z);

      rigRoot = new THREE.Group();
      rigRoot.name = 'PSXME_Character';
      rigRoot.add(obj);
      scene.add(rigRoot);

      rigMeshes = [];
      bonesByName = {};
      boneRestQuats = {};

      obj.traverse((child) => {
        if (child.isBone) {
          bonesByName[child.name] = child;
          boneRestQuats[child.name] = child.quaternion.clone();
        }
        if (child.isMesh) {
          child.material = createPSXMaterial(defaultTex);
          rigMeshes.push(child);
        }
      });

      setStatus('Rig ready — upload front & back photos');
      updateViewportResolution();
      updatePSXShaderUniforms();
    },
    undefined,
    (err) => {
      console.error('FBX load error:', err);
      setStatus('Error loading male_casual.fbx');
    }
  );
}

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
async function handlePhotoUpload(side, file) {
  if (!file) return;
  setStatus(`Processing ${side} photo (${chkRemoveBg.checked ? 'removing background' : 'direct'})...`);
  const fd = new FormData();
  fd.append('side', side);
  fd.append('remove_bg', chkRemoveBg.checked ? 'true' : 'false');
  fd.append('file', file);

  try {
    const res = await fetch('/api/photo/upload', { method: 'POST', body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Upload failed (${res.status})`);
    }
    const data = await res.json();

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
    stateEl.textContent = file.name;

    setActiveSide(side);
    btnBake.disabled = false;
    await bakeTextureNow();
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

function setActiveSide(side) {
  state.activeSide = side;
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    const active = btn.dataset.side === side;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  syncAlignSliders();
  drawAlignmentCanvas();
}

document.querySelectorAll('.tab-btn').forEach((btn) => {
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
  };
}

function scheduleBake(delayMs = 120) {
  if (!state.photos.front.id && !state.photos.back.id) return;
  clearTimeout(state.bakeTimer);
  state.bakeTimer = setTimeout(bakeTextureNow, delayMs);
}

async function bakeTextureNow() {
  if (!state.photos.front.id && !state.photos.back.id) return;
  if (state.isBaking) return;
  state.isBaking = true;
  setStatus('Baking PSX UV texture...');

  const payload = {
    front_id: state.photos.front.id,
    back_id: state.photos.back.id,
    front_align: state.photos.front.align,
    back_align: state.photos.back.align,
    style: collectStyleParams(),
  };

  try {
    const t0 = performance.now();
    const res = await fetch('/api/bake', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`Bake failed (${res.status})`);
    const blob = await res.blob();
    const ms = Math.round(performance.now() - t0);

    if (state.bakedBlobUrl) URL.revokeObjectURL(state.bakedBlobUrl);
    state.bakedBlob = blob;
    state.bakedBlobUrl = URL.createObjectURL(blob);

    atlasPreview.src = state.bakedBlobUrl;
    atlasMode.textContent = `${payload.style.tex_res}px · ${payload.style.color_bits}b`;
    applyTextureToRig(state.bakedBlobUrl);
    setStatus(`Baked PSX texture in ${ms}ms`);
  } catch (err) {
    console.error(err);
    setStatus(`Bake error: ${err.message}`);
  } finally {
    state.isBaking = false;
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
const styleInputs = [
  ['rngDither', 'valDither'],
  ['rngContrast', 'valContrast'],
  ['rngSaturation', 'valSaturation'],
  ['rngSharpen', 'valSharpen'],
  ['rngSeam', 'valSeam'],
];
for (const [id, outId] of styleInputs) {
  $(id).addEventListener('input', (e) => {
    $(outId).textContent = parseFloat(e.target.value).toFixed(2);
  });
  $(id).addEventListener('change', () => scheduleBake(50));
}
for (const selId of ['selTexRes', 'selColorBits', 'selPalette']) {
  $(selId).addEventListener('change', () => scheduleBake(40));
}

// PSX Renderer Controls
$('selRenderRes').addEventListener('change', updateViewportResolution);
$('rngJitter').addEventListener('input', updatePSXShaderUniforms);
$('chkAffine').addEventListener('change', updatePSXShaderUniforms);
$('chkCrt').addEventListener('change', updatePSXShaderUniforms);

// Animation & Camera Presets
document.querySelectorAll('[data-anim]').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.animMode = btn.dataset.anim;
    document.querySelectorAll('[data-anim]').forEach((b) =>
      b.classList.toggle('is-active', b === btn)
    );
  });
});

const camPresets = {
  front: { pos: [0, 1.02, 2.65], target: [0, 0.90, 0] },
  back: { pos: [0, 1.02, -2.65], target: [0, 0.90, 0] },
  threequarter: { pos: [1.65, 1.12, 2.05], target: [0, 0.90, 0] },
  face: { pos: [0, 1.56, 0.95], target: [0, 1.52, 0] },
};

document.querySelectorAll('[data-cam]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const p = camPresets[btn.dataset.cam];
    if (!p) return;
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
  const res = await fetch('/assets/man_tex.png');
  triggerDownload(await res.blob(), 'man_tex.png');
  setStatus('Downloaded original man_tex.png');
});

$('btnExportGlb').addEventListener('click', () => {
  if (!rigRoot) return;
  setStatus('Exporting rigged GLB model...');

  // Reset to clean A-pose and temporarily swap to standard material so GLTFExporter embeds the PSX texture cleanly
  const prevAnim = state.animMode;
  const prevRotY = rigRoot.rotation.y;
  state.animMode = 'apose';
  resetBonesToRest();
  rigRoot.rotation.y = 0;

  const savedMats = [];
  const exportMat = new THREE.MeshStandardMaterial({
    map: currentTexture,
    roughness: 0.92,
    metalness: 0.0,
  });

  for (const mesh of rigMeshes) {
    savedMats.push(mesh.material);
    mesh.material = exportMat;
  }

  const exporter = new GLTFExporter();
  exporter.parse(
    rigRoot,
    (glbBuffer) => {
      // Restore PSX materials & animation
      rigMeshes.forEach((mesh, i) => {
        mesh.material = savedMats[i];
      });
      exportMat.dispose();
      rigRoot.rotation.y = prevRotY;
      state.animMode = prevAnim;

      const blob = new Blob([glbBuffer], { type: 'model/gltf-binary' });
      triggerDownload(blob, 'psxme_character.glb');
      setStatus('Exported rigged psxme_character.glb');
    },
    (err) => {
      rigMeshes.forEach((mesh, i) => {
        mesh.material = savedMats[i];
      });
      exportMat.dispose();
      rigRoot.rotation.y = prevRotY;
      state.animMode = prevAnim;
      console.error(err);
      setStatus('GLB export failed');
    },
    { binary: true }
  );
});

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

window.addEventListener('resize', updateViewportResolution);

// Boot
initRig();
animate();
