# PSXME — Master Architecture & Mechanics (Single Source of Truth)

> **MAINTENANCE RULE (MANDATORY ON EVERY PC & AGENT SESSION):**
> This file (`ARCHITECTURE.md`) is the **one true source of truth** for the PSXME project.
> Whenever any system, AI model, rig coordinate, API endpoint, shader, export pipeline, or UI control is added, changed, or removed — on any computer — **this document MUST be updated in the same commit**.

---

## 1. Project Overview

**PSXME** is a local web application that turns Front & Back photos (plus optional Left/Right side head scans) of a real person into an authentic **PlayStation 1 (PSX) era** rigged 3D character applied to `male_casual.fbx`.

- **Backend**: Python 3.12 + FastAPI + Uvicorn + OpenCV + NumPy + SciPy + Pillow + MediaPipe + rembg (ONNX Runtime with GPU acceleration).
- **Frontend**: Vanilla ES Modules + Three.js (`FBXLoader`, `OrbitControls`, `GLTFExporter` served locally from `node_modules/three`, zero CDN dependency).
- **Repository**: `https://github.com/Litzer-dev/PSXME`

### Directory Layout
```
PSXME/
├── ARCHITECTURE.md          # Single source of truth (this file)
├── ROADMAP.md               # Feature roadmap & open-source AI upgrade guide
├── README.md                # Quick-start guide
├── run.py                   # 1-command launcher (prints GPU info, starts server on :8420, opens browser)
├── requirements.txt         # Python dependencies
├── package.json             # Local Three.js dependency
├── male_casual.zip          # Original untouched rig archive
├── assets/
│   ├── packs/
│   │   ├── male/            # PSX Male Pack (PSX_Male_Character_Pack.fbx + Character_1..4.png)
│   │   └── female/          # PSX Female Pack (PSX Female Pack.fbx — cleaned bald heads, 0 flipped normals + Woman_1..4.png)
│   ├── hairstyles/          # 18 modular PSX .glb hairstyles (Hair_01..12 + 6 women's styles Hair_13..18)
│   ├── animations/          # Extracted Mixamo Locomotion Pack FBXs (idle, walking, running, strafes, turns, jump)
│   ├── male_casual.fbx      # Legacy single-character FBX
│   └── man_tex.png          # Legacy reference texture
├── models/
│   └── hair_segmenter.tflite# Auto-downloaded (~781 KB, gitignored) MediaPipe Hair Segmenter
├── gallery/                 # Persistent local saved scans (gitignored; per-scan meta.json, PNGs, thumb.png)
├── backend/
│   ├── __init__.py
│   ├── hardware.py          # Cross-platform GPU detection (CUDA, DirectML, ROCm, Metal/CoreML, CPU)
│   ├── mixamo_fbx_export.py # Headless Blender converter: GLB -> T-pose 22-bone Mixamo FBX for toyxyz_RGBMocap
│   ├── fbx_mesh.py          # Binary FBX 7400 parser, UV-to-3D lookup tables, rig silhouettes
│   ├── gallery_store.py     # Persistent disk gallery CRUD (Male/Female saved scans, thumbnails, reload)
│   ├── photo_prep.py        # rembg cutout + edge refinement, MediaPipe Heavy pose align, TPS warp, FaceMesh crop
│   ├── pose_tracker.py      # Real-time webcam body & FaceMesh yaw/pitch tracking + burst sharpness scorer
│   ├── hair_sculpt.py       # MediaPipe Hair Segmenter + tapered low-poly PSX hairstyle mesh generator
│   ├── psx_baker.py         # 3D-to-UV projection, eroded Voronoi fill, shadow lift, Bayer RGB555 & CLUT baker
│   └── server.py            # FastAPI REST API + static file server
└── frontend/
    ├── index.html           # 3-column PSXME Studio Workbench + AI Camera Booth modal
    ├── styles.css           # Token-driven dark studio UI
    ├── mixamo_retarget.js   # Real-time Mixamo FBX loader & world-space delta retargeter (T-pose arm calibration)
    └── app.js               # Three.js PSX shader viewer, Mixamo preview + WASD playable controller, camera booth, exports
```

---

## 2. 3D Rig Catalog & Coordinate System (Male & Female PSX Packs)

PSXME supports **8 selectable Male & Female PSX character rigs** via `RIG_CATALOG` in `backend/server.py` (lazy-cached on demand by `get_rig(rig_id)`):
- **PSX Male Pack** (`assets/packs/male/PSX_Male_Character_Pack.fbx`, FBX v7400, shared `Armature`):
  - `male_1` (`Male_1` / `Cube.001`), `male_2` (`Male_2` / `Cube.002`), `male_3` (`Male_3` / `Cube.003`), `male_4` (`Male_4` / `Cube.004`) — 292–302 vertices each.
- **PSX Female Pack** (`assets/packs/female/PSX Female Pack.fbx`, FBX v7400, shared `Armature.001`):
  - `female_1` (`Woman_1` / `Cube.002`, 310 verts), `female_2` (`Woman_2` / `Cube.003`, 312 verts), `female_3` (`Woman_3` / `Cube.004`, 332 verts), `female_4` (`Woman_4` / `Cube.001`, 323 verts).
  - Cleaned in Blender: all predetermined built-in hair geometry removed and all 4 female heads unified to an identical symmetrical bald skull (`±0.072m`) with `0` flipped normals (fixed 22 inverted torso normals on `Woman_1` and 4 on `Woman_3`).
- **Canonical A-Pose Normalization** (`backend/fbx_mesh.py`, `frontend/app.js`):
  - Both Blender-exported packs use `Lcl Rotation = [-90, 0, 0]`; `_parse_fbx_geometry(..., rotate_x_neg90=True, normalize_height=1.73)` converts `(x, y, z) → (x, +z, -y)`, normalizes every character to **`1.73 m` standing height** (`Y = 0` feet, `+Z` Front), and articulates the pack's straight-down arms outward by **`±24°`** around the shoulder pivots (`_apply_pack_apose`) into a true **A-Pose** matching the user's A-Pose 1-to-1.
  - `frontend/app.js` applies the identical `applyPackAPoseToPoint()` formula when generating the 0%-overlap Front/Back Atlas UVs so backend projection and Three.js rendering match to the sub-pixel.
- **Shared Pack Skeleton Bones** (both Male & Female packs):
  - `Hip`, `Chest`, `Head`, `UpperArm.L/R`, `LowerArm.L/R`, `Hand.L/R`, `Upperleg.L/R`, `Lowerleg.L/R`, `Foot.L/R` — mapped automatically via multi-alias lookup in `frontend/mixamo_retarget.js` (also retains compatibility with legacy `male_casual.fbx` bone names).
- **Orthographic Projection Canvas** (`backend/fbx_mesh.py`):
  - Resolution: **`768 × 1536`** (isotropic `1:2` aspect ratio).
  - World bounds: `X ∈ [-0.48, +0.48]`, `Y ∈ [-0.08, +1.84]`.
  - Front projection uses `+x`; Back projection uses `-x` (viewed from `-Z`).
- **Measured Ground-Truth 3D Anchors** (measured directly from `male_casual.fbx` + `man_tex.png` UV-to-3D map):
  - **Eyes**: `X = ±0.0265`, `Y = 1.5985`, `Z ≈ +0.092`
  - **Nose Tip**: `X = 0.000`, `Y = 1.5585`, `Z = +0.108`
  - **Mouth Corners**: `X = ±0.020`, `Y = 1.5344`, `Z ≈ +0.087`
  - **Ears**: `X = ±0.072`, `Y = 1.552..1.592` (center `1.574`), `Z = -0.014..+0.006`
  - **Shoulders**: `X = ±0.185`, `Y = 1.375`
  - **Elbows / Wrists**: `X = ±0.255, Y = 1.105` / `X = ±0.295, Y = 0.840`
  - **Hips / Knees / Ankles**: `Y = 0.910` / `0.485` / `0.085`
- **Skeleton Bones**: `rig`, `pelvis`, `spine`, `chest`, `neck`, `head`, `shoulder_left/right`, `upper_arm_left/right`, `forearm_left/right`, `hand_left/right`, `thumb.01/02.L/R`, `f_middle.01.L/R`, `thigh_left/right`, `shin.L/R`, `foot_left/right`.

---

## 3. Cross-Platform GPU & Hardware Acceleration (`backend/hardware.py`)

`detect_hardware()` runs automatically at startup, detects the primary discrete GPU over integrated graphics, selects the fastest available ONNX Runtime execution provider, passes `providers=HARDWARE.ort_providers` into every `rembg` session, and displays the active accelerator in the topbar (`GET /api/system/hardware`).

| Platform & GPU | Preferred ONNX Runtime Provider | Recommended Package |
|---|---|---|
| **Windows + AMD / Intel GPU** | `DmlExecutionProvider` (DirectML) | `pip uninstall -y onnxruntime && pip install onnxruntime-directml` |
| **Windows / Linux + NVIDIA GPU** | `CUDAExecutionProvider` (→ DirectML fallback on Win) | `pip uninstall -y onnxruntime && pip install onnxruntime-gpu` |
| **Linux + AMD GPU** | `ROCMExecutionProvider` | `pip install onnxruntime-rocm` |
| **macOS Apple Silicon (M1–M4)** | `CoreMLExecutionProvider` (Metal / ANE) | `pip install -U onnxruntime` |
| **Fallback (Any OS)** | `CPUExecutionProvider` | `pip install onnxruntime` |

---

## 4. AI Models & Computer Vision Mechanics

### A. Hybrid Human-Locked Background Cutout (`backend/photo_prep.py`)
- Uses `rembg` with selectable local models (auto-downloaded and cached on first use):
  - `birefnet-portrait` (default — highest portrait/hair accuracy; auto-routed to CPU on DirectML to avoid DirectML Swin-Transformer `E_OUTOFMEMORY` crash, with automatic CPU fallback on any GPU OOM)
  - `bria-rmbg` (BRIA RMBG high-precision background removal)
  - `isnet-general-use` (sharp edges, DirectML GPU-accelerated)
  - `u2net_human_seg` (full-body human segmentation, DirectML GPU-accelerated)
  - `u2netp` (lightweight fallback)
- **Human-Only Mask Gate (`_apply_human_mask_gate`)**: Multiplies every `rembg` cutout by MediaPipe Pose Heavy's human-only `segmentation_mask` (`enable_segmentation=True`) with a soft `~2.2%` safety halo, eliminating touching non-human room objects (chairs, towels, curtains, bags) while keeping `rembg`'s sharp hair/finger edges.
- Post-cutout `_refine_cutout_rgba()` pipeline:
  1. **Largest connected component** filter removes stray background objects.
  2. **Alpha matte tightening** (`(a - 0.08) / 0.86`) removes semi-transparent background halos.
  3. **Edge color decontamination** replaces semi-transparent fringe RGB with nearest solid interior RGB via OpenCV distance transform.

### B. Pose-Guided Alignment & Thin-Plate Spline Body Warp (`backend/photo_prep.py`)
- Runs **MediaPipe Pose Heavy (`model_complexity=2`, `static_image_mode=True`, `enable_segmentation=True`)** on uploaded/captured photos to extract 17 landmarks.
- **Nose-to-Ankle Anatomical Scaling**: When Nose and Ankles are detected, locks vertical scale and Y offset directly from **Nose (`1.595m`) → Ankles (`0.085m`)** so voluminous/curly hair and different user heights never push the face off the 3D head.
- When `pose_warp > 0` (default `0.60`), applies a regularized **Thin-Plate Spline (`scipy.interpolate.RBFInterpolator`, `smoothing=120.0`)** with `LM_NOSE` as a single rigid head anchor (eyes/mouth excluded to prevent facial distortion) using per-rig anatomical profiles (`pack` vs `classic`).

### C. Guided AI Webcam Auto-Capture Booth (`backend/pose_tracker.py`, `frontend/app.js`)
- **Step 1 (`front`) & Step 2 (`back`)**: Streams `320px` probe frames to `POST /api/camera/analyze` using **MediaPipe Pose Heavy (`model_complexity=2`)**. Checks 5 live gates:
  1. `full_body` — head-to-ankles visible (`torso_vis >= 0.35`, `ankle_vis >= 0.15` so long/dark pants and back-facing views track reliably), centered, `46%–94%` frame height.
  2. `facing` — raw unmirrored shoulder X order (`L_SHOULDER.x > R_SHOULDER.x` for Front, reversed for Back) and **true pixel-space aspect-corrected** shoulder-span/height ratio (`>= 0.12`) so 16:9 widescreen webcams never reject narrow/female shoulders.
  3. `pose` — level shoulders & hips + verified **A-pose** arm abduction angle (`8°–46°` in true pixel-space degrees).
  4. `quality` — Laplacian sharpness ≥ `28.0` and mean brightness ∈ `[42, 230]`.
  5. `stillness` — mean inter-frame landmark displacement ≤ `0.014`.
- **Streamlined A-Pose Flow**: Default **AI A-Pose Auto-Capture** completes cleanly in 2 steps (**1. Front A-Pose → 2. Back A-Pose**); **AI Side Scan** remains available as an optional standalone button.
- **Sharpness Burst Capture**: Each capture grabs a full-resolution burst (5 frames body / 3 frames side scan) and sends it to `POST /api/camera/burst-upload`, where `pick_sharpest_frame()` selects the crispest frame by central Laplacian variance.

### D. Modular 3D Hairstyles & Hanging-Hair Cleanup (`backend/hair_sculpt.py`, `backend/psx_baker.py`, `frontend/app.js`)
- **18 Modular PSX `.glb` Hairstyles** (`assets/hairstyles/Hair_01..18.glb`, served via `GET /api/hair/catalog`): 12 imported styles (`Buzz Fade` through `Dreadlocks`) + 6 Blender-sculpted women's styles (`Bob Cut`, `Long Wavy`, `High Ponytail`, `Twin Pigtails`, `Space Buns`, `Pixie Cut`).
- **Auto-Detection & Auto-Fit**: MediaPipe Hair Segmenter (`models/hair_segmenter.tflite`, loaded via `model_asset_buffer`) extracts median hair RGB and classifies style (`auto` selected by default). `updateHairShellTransform()` measures the active rig's **exact skinned skull bounds** via `SkinnedMesh.getVertexPosition()` so every hairstyle fits `Male 1–4`, `Female 1–4`, and `Classic Male` with ~1.2–1.4 cm clearance and zero forehead clipping.
- **Hanging-Hair Neck/Shoulder Cleanup (`_clean_hanging_hair`)**: Before baking, inpaints detected hair pixels hanging below the jawline (`Y < 1.545m`) on front and back photos so long hair doesn't smear onto the 3D rig's neck, collar, or upper shirt under modular 3D hair.

---

## 5. 3D-to-UV Texture Baking & PSX Graphics Engine

### Backend Baker (`backend/psx_baker.py` & `backend/fbx_mesh.py`)
0. **0%-Overlap Front/Back Atlas UV Remapping with Dedicated High-Density Head Band**: `backend/fbx_mesh.py` (`_build_front_back_atlas_uvs`) and `frontend/app.js` (`buildAtlasUVsForMesh`) generate identical non-overlapping Atlas UVs in normalized `1.73m` rest space:
   - **Body zone (`v ∈ [0.02, 0.68]`)**: Left half (`u ∈ [0.02, 0.48]`) = Front, Right half (`u ∈ [0.52, 0.98]`) = Back.
   - **Dedicated High-Density Head/Face Band (`v ∈ [0.71, 0.98]`)**: Front Face (`u ∈ [0.03, 0.47]`) and Back Head (`u ∈ [0.53, 0.97]`) — boosts front face resolution ~7.5× to **3,200–3,997 texels** across all 9 rigs (classic PS1 character layout) with zero overlap.
   - `/assets/` serves `Cache-Control: no-store` with per-boot `?v={BOOT_ID}` query busting on `fbx_url`, `default_texture_url`, and silhouette URLs.
1. **Hanging-Hair Cleanup, Shadow Lift & Skin Denoise**: Inpaints long hair below the jawline (`Y < 1.545m`), then runs edge-preserving bilateral denoise + LAB luminance local illumination equalization and shadow recovery (`shadow_lift`).
2. **Eroded-Interior Voronoi Fill**: Erodes the body silhouette inward by `edge_inset` px (default `6px`), using a gentler `2px` inset in the upper head/neck zone (top 28%) so narrow necks, ears, and jawlines keep real skin pixels.
3. **3D Normal-Weighted Projection**:
   - Samples `rig.pos_map` and `rig.norm_map` (`256×256`) to blend Front (+Z) and Back (−Z) smoothly via smoothstep on `nz`. On the head (`Y ≥ 1.47`), pushes the front/back transition behind the ears (`nz ∈ [-0.28, +0.02]`) so dark back-of-head hair never bleeds forward onto the cheeks or temples.
   - Side-profile scans (`face_views.left/right`) blend strictly into the **ear/sideburn zone** (`Y ∈ [1.540, 1.675]`, `Z ∈ [-0.065, +0.022]`, `|nx| > 0.55`) with Reinhard LAB color matching so nose/mouth never smear onto the cheeks and ears never drop onto the neck.
   - Optional manual close-up face (`face_id`) blends via an elliptical facial-oval feather with Reinhard LAB color matching.
4. **UV Island Padding**: 10-iteration neighbor dilation eliminates dark UV seam bleed.
5. **PSX Stylization**:
   - Unsharp detail boost (extra boost on front face UV island).
   - Contrast & saturation tuning.
   - Downscale to `tex_res` (`64` / `128` / `256`) with **face-priority 1-tier higher resolution** (`face_boost`).
   - **RGB555 (5-bit)** quantization (or 4/6/8-bit) with **4×4 Bayer ordered dithering**, tapered in deep blacks (`luma < 28`) to prevent greenish checker noise on black clothing, plus optional **CLUT palettization** (16–256 colors).
   - Nearest-neighbor upscale back to `256×256` RGBA (`man_tex.png` drop-in format).

**Texture quality pass** in `backend/psx_baker.py` repairs enclosed alpha gaps up to 160 pixels in area and 20 pixels across with Telea inpainting. Shadow lift uses alpha-weighted luminance at quarter resolution. Morphological edges protect facial details and fabric lettering from bilateral smoothing. Sharpening stays within local RGB extrema. A bounded exposure ratio from reliable, similar-color samples tapers across the body seam, excluding the head. These changes reuse the existing controls and require no extra model weights.

**Optional AI texture passes** in `backend/texture_ai.py` run locally on ONNX Runtime CPU with four inference threads. Run `python install_texture_models.py` once per machine to install the pinned, SHA-256 checked [GFPGAN 1.4](https://huggingface.co/facefusion/models-3.0.0/blob/main/gfpgan_1.4.onnx) and [LaMa FP32](https://huggingface.co/Carve/LaMa-ONNX) files under `models/`. The installer downloads model files only. Both controls default to off and persist in gallery style metadata.

- `face_restore` ranges from 0 to 1. GFPGAN processes a square 512px portrait from the center close-up or the aligned front head region. Only the feathered detail difference is blended back before quantization. The latest center capture replaces any older center upload. Restoration can synthesize features.
- `ai_repair` enables LaMa for hanging hair below the jaw and enclosed alpha gaps up to 18,000 pixels and 200 pixels across. Small pinholes still use Telea. Only masked pixels are replaced. Open silhouette gaps and unseen body surfaces are excluded.
- The two sessions load on demand. A lock serializes inference and a six-entry in-memory cache avoids repeating predictions for unchanged crops. If inference fails, the baker retains original face detail or uses OpenCV for repairs. The UI shows per-bake results via the `X-Texture-AI` response header.

### Frontend Three.js PSX Viewport (`frontend/app.js`)

**Studio layout** in `frontend/index.html`, `frontend/studio.js` and `frontend/styles.css` places the character controls on the left and the Texture, Hair and Render tabs on the right. Camera controls and the animation bar sit outside the rendered frame. The header opens Gallery, Save and Export. A persistent status bar shows progress. At widths up to 980px the preview comes first and the Character and Appearance tabs switch panels. Focus view hides both panels. A ResizeObserver resizes the drawing buffer when the viewport changes.

**Preview scene** uses a radial backdrop, brighter three-light setup, fading perspective grid, contact shadow and a floor ring that hides during WASD play. Screenshots and GIFs include the scene. GLB and Godot exports include only the character hierarchy. The alignment silhouette uses the same lavender accent as the studio controls.

**Console presets** update texture resolution, color depth, palette, dithering, face boost, viewport resolution, snapping, affine mapping and CRT overlay. Classic uses 128px RGB555 at 240p, Hero uses 256px RGB555 at 240p with stronger face detail and lighter snapping, and Dreamcast / Early PS2 uses 256px RGB888 at native viewport resolution without snapping, affine distortion or scanlines. Gallery saves retain the texture settings. Viewport effects remain session controls.

**Hair customization** stores optional `hair_settings` with hex `color`, `manual` color override, `height` and `width` scales and vertical `offset` in meters. Older scans use neutral fit and automatic color. Manual color survives rebakes. Use photo hair color samples the current photos. Automatic fitting runs on rebake only for Auto. Request revisions discard superseded fits and mesh loads.

- Custom `MeshLambertMaterial` (`onBeforeCompile`) implementing:
  - **PS1 Clip-Space Vertex Snapping** (`uSnapRes`) after `#include <project_vertex>`.
  - **Affine Texture Mapping** (`vMapUv *= vPsxW` *after* `gl_Position` is projected, divided by `vPsxW` in fragment shader).
  - **`THREE.NearestFilter`** with `generateMipmaps = false`.
- Selectable internal render resolution (`180p` / `240p` / `360p` / `HD`) upscaled with CSS `image-rendering: pixelated` + toggleable CRT scanlines.
- **Mixamo Locomotion Retargeting & Playable WASD Mode** (`frontend/mixamo_retarget.js`, `frontend/app.js`):
  - Loads all 10 Mixamo Locomotion Pack clips from `assets/animations/*.fbx` (`idle`, `walk`, `run`, `strafe_left`, `strafe_right`, `strafe_left_run`, `strafe_right_run`, `jump`, `turn_left`, `turn_right`) onto an invisible Mixamo driver skeleton with horizontal root-motion stripped (`makeClipInPlace`).
  - Performs **live world-space rotation delta retargeting** (`worldDelta = srcWorldCur * inv(srcWorldRest)`) onto all **25/25 mapped bones** of `male_casual.fbx` (including fingers & thumbs) with automatic **A-pose → T-pose arm/hand calibration** and scaled vertical pelvis bounce/jump transfer.
  - Supports 1-click animation preview (`Idle`, `Walk`, `Run`, `Strafe L`, `Strafe R`, `Jump`, `Turntable`, `A-Pose`) AND **Play WASD** third-person playable mode (`WASD` / Arrows move relative to camera, `Shift` sprint, `Space` parabolic jump, mouse drag orbit, `Esc` exit).
- **Exports**:
  - `man_tex.png` (baked 256×256 PSX texture)
  - `psxme_character.glb` includes the selected skinned mesh, skeleton, skin weights, texture and optional head-attached hair. `frontend/character_export.js` clones the hierarchy, removes preview transforms, restores bone rotations and pelvis position, then exports with an empty animation list. Preview Mixamo clips stay in the studio.
  - `psxme_godot.zip` uses the same GLB plus a Godot 4 scene, runtime material setup, unshaded nearest-sampling vertex snap shader and instructions. Extract the folder into a project and instance `character.tscn`. Set Snap Height to zero to disable snapping. The ZIP uses Three.js bundled fflate.
  - `psxme_turntable.gif` (24-frame 360° PSX capture encoded server-side via Pillow)
  - `psxme_render.png` (current PSX viewport screenshot)

---

## 6. HTTP API Reference (`backend/server.py`)

| Method & Path | Purpose |
|---|---|
| `GET /` | Serves `frontend/index.html` |
| `GET /api/system/hardware` | Returns detected GPU, vendor, active ONNX provider, and install hint |
| `GET /api/rig/info` | Returns rig stats, normalized bounds, hardware info, and asset URLs |
| `GET /api/rig/silhouette/{side}` | Returns `768×1536` translucent rig alignment silhouette PNG (`front` / `back`) |
| `POST /api/photo/upload` | Uploads `front`, `back`, or `face`; runs cutout, pose detection, and auto-alignment |
| `GET /api/photo/{photo_id}/preview` | Returns segmented RGBA PNG for the alignment canvas |
| `POST /api/camera/analyze` | Evaluates live webcam probe frame (`front`, `back`, `face_center`, `face_left`, `face_right`, `face_up`) |
| `POST /api/camera/burst-upload` | Picks sharpest burst frame, runs cutout/crop & alignment |
| `POST /api/bake` | Bakes and returns `256×256` PSX texture PNG from front/back/face views + style params |
| `GET /api/hair/catalog` | Returns all 18 modular PSX `.glb` hairstyles (`Hair_01..18`) with labels and categories |
| `POST /api/hair/fit` | Runs MediaPipe Hair Segmenter and returns hair classification, median RGB color, and matched `.glb` URL |
| `POST /api/export/mixamo-fbx` | Converts a rigged `.glb` via headless Blender into a T-pose 22-bone Mixamo `.fbx` with embedded PSX textures and flat sole contact planes for `toyxyz_RGBMocap` |
| `POST /api/export/gif` | Encodes base64 viewport frames into a loopable palette-optimized `.gif` |
| `GET /api/gallery` | Lists saved scans (optional `?gender=male\|female`) and returns Male/Female/Total counts |
| `POST /api/gallery/save` | Saves or updates a scan (photos, rig, alignment, PSX style, hair style and fit, 3D thumbnail) in `gallery/`. Updates replace the capture set. Expired photo IDs return HTTP 409 before writing |
| `POST /api/gallery/{scan_id}/load` | Reloads saved scan photos into `PHOTO_STORE` and returns full metadata for editing/re-baking |
| `GET /api/gallery/{scan_id}/thumb` | Serves the saved scan's PSX 3D thumbnail PNG |
| `PATCH /api/gallery/{scan_id}` | Renames a saved scan or changes its Male/Female category |
| `DELETE /api/gallery/{scan_id}` | Permanently deletes a saved scan folder from `gallery/` |

---

## 7. Setting Up on Another PC

```bash
git clone https://github.com/Litzer-dev/PSXME.git
cd PSXME
pip install -r requirements.txt
npm install
```

Then enable GPU acceleration for that machine's hardware:
- **Windows (AMD Radeon / Intel Arc)**: `pip uninstall -y onnxruntime && pip install onnxruntime-directml`
- **Windows / Linux (NVIDIA RTX/GTX)**: `pip uninstall -y onnxruntime && pip install onnxruntime-gpu`
- **macOS (Apple Silicon M1–M4)**: already uses Metal/CoreML via standard `onnxruntime`

Launch:
```bash
python run.py
```
First run automatically downloads and caches `models/hair_segmenter.tflite` (~781 KB), MediaPipe `pose_landmark_heavy.tflite`, and the selected `rembg` cutout weights (e.g., `birefnet-portrait`).

---

## 8. Version & Milestone Log

- `2936d47` — Initial PSXME studio: FBX binary parser, 3D UV baker, Three.js PSX shader viewer, PNG/GLB/GIF exports.
- `dce760a` — Local MediaPipe Pose Guided AI Webcam Auto-Capture Booth.
- `a669665` — Fixed Three.js affine UV shader ordering, bake queue race, and live texture uploads.
- `fea4b0d` — Upgraded to BiRefNet/ISNet cutout + edge refinement, MediaPipe Heavy pose alignment + TPS warp, and 5-frame sharpness burst.
- `40a25bc` — Doubled projection canvas to `768×1536`, added eroded-interior Voronoi limb cleanup, LAB shadow lift, bilateral skin denoise, and face-priority detail.
- `e8f3906` / `5306f08` / `cbe2fc2` / `f21f4bb` — Added FaceMesh side-profile scanning, Reinhard LAB color matching, dark-fabric dither tapering, and kept natural full-body front face.
- `d66ed7b` / `13c06b6` / `c392ca9` — Added MediaPipe Hair Segmenter (`model_asset_buffer`), replaced dome shell with tapered PSX hair styles, added cross-platform GPU acceleration (`hardware.py` + DirectML/CUDA/ROCm/Metal).
- `ed7b3f0` — Calibrated exact 3D eye, nose, mouth, and ear coordinates directly from `male_casual.fbx` + `man_tex.png`.
- `99f2152` — Added `ARCHITECTURE.md` as the single source of truth for PSXME.
- `2a73db4` — Integrated Mixamo Locomotion Pack (`assets/animations/*.fbx`) with real-time world-space delta retargeting (`mixamo_retarget.js`), animation preview buttons, and live third-person **Play WASD** controller.
- `0b624d1` — Included `hand_left`/`hand_right` in A-pose → T-pose rest calibration so wrists align naturally with forearms during Mixamo playback.
- `163bc87` — Normalized destination bone lookup (`shin.L` → `shinL`, `shin.R` → `shinR`) in `mixamo_retarget.js` so knee/shin bones animate with full bend during Mixamo locomotion.
- `345fa37` — Mapped all 25/25 `male_casual.fbx` bones (including `thumb.01/02` and `f_middle.01` L/R) with full T-pose arm/hand chain calibration.
- `9b68977` — Replaced base rig with selectable **PSX Male Pack (`male_1..4`)** & **PSX Female Pack (`female_1..4`)** multi-character catalog, canonical Y-up/1.73m normalization, instant pack mesh switching, and Mixamo bone retargeting for both packs.
- `9e4c1c8` / `7c02b6a` — Added `Cache-Control: no-store` on `/` and `/static/*` and independent UpperArm/LowerArm T-pose calibration for bent-elbow rigs.
- `2c58286` / `755d012` — Fixed detached/floating limbs and lying-flat bug by driving outermost pack bones without `skeleton.pose()`, added per-boot cache-busting on frontend assets, and restored `Classic Male`.
- `9209ed3` — Added per-rig anatomical landmark profiles (`pack` vs `classic`), tightened TPS arm warp (`pose_warp=0.92`, `smoothing=120`) to prevent shirt bleed onto bare forearms, and streamlined AI Camera Booth to a strict 2-step **Front + Back A-Pose** capture.
- `36ebd02` — Added synchronized **0%-overlap Front/Back Atlas UV remapping** in `fbx_mesh.py` and `app.js`, completely eliminating multi-triangle UV stacking artifacts on `Male 1–4`, `Female 1–4`, and `Classic Male`.
- `79c4051` / `aaff78a` / `20777b6` — Articulated Male/Female pack geometry & Atlas UVs into a true **24° A-Pose**, added `mixamo.applyAPose()` for 3D A-pose preview, enforced exact head-to-toe frame-fit scaling, and excluded facial landmarks from body TPS warping.
- `7c4ce4d` / `b0c126a` — Replaced heuristic arm-width thresholds with exact FBX Skin Cluster / `skinIndex` bone weights (`UpperArm/LowerArm/Hand L & R`) and fixed 8.2 cm vertical UV offset in `buildAtlasUVsForMesh()`.
- `e3c82c8` — Added persistent **Saved Scans Gallery** (`backend/gallery_store.py`, `/api/gallery/*`, Male & Female tabs) to save, browse, reload/edit, update, rename, and delete PSX character scans across sessions.
- `2e03ae4` — Added **18 modular PSX `.glb` hairstyles** (12 imported + 6 Blender-sculpted women's styles) with `SkinnedMesh.getVertexPosition()` skull auto-fit, cleaned & unified all 4 female bald heads in Blender (`0` flipped normals, removed `Woman_1` belly hole & built-in hair), added **Hybrid Human-Locked Cutout** (`rembg` + MediaPipe human mask gate + `bria-rmbg` + DirectML BiRefNet CPU routing), upgraded face detail ~7.5× via **Dedicated High-Density Head/Face UV Band** + behind-ear seam + hanging-hair neck/shoulder inpainting, fixed 16:9 aspect-ratio shoulder/arm tracking & back-facing ankle visibility, and added Nose-to-Ankle anatomical alignment + `/assets/` cache-busting.
- `7abd2b3` — Added `ROADMAP.md` documenting planned features, priority upgrades, and local open-source AI models/tools for PSXME.
- `45065fe` — Redesigned PSXME studio UI, added console era presets, optional local ONNX GFPGAN/LaMa texture repair (`backend/texture_ai.py`, `install_texture_models.py`), rigged Godot 4 export bundle (`frontend/character_export.js`), and regression test suite (`tests/`).
- Latest — Added **Mixamo FBX (RGBMocap)** exporter (`backend/mixamo_fbx_export.py`, `POST /api/export/mixamo-fbx`, `#btnExportMixamoFbx`) converting PSXME characters (body, baked PSX texture, modular 3D hair) into standard T-pose 22-bone `mixamorig:*` FBXs with suffix-safe weight remapping, clamped ankle joints, and flat sole contact planes verified in `toyxyz_RGBMocap`.
