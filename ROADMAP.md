# PSXME — Feature Roadmap & Open-Source Upgrade Guide

A curated roadmap of high-impact features and **local, open-source AI models & tools** that can elevate **PSXME** from a PS1 photo-to-rig studio into a complete retro character creation & game-ready pipeline.

---

## Current progress

- **Available** — Gallery updates replace old captures and preserve hair fit and color. Use photo hair color restores a sampled color after manual edits.
- **Partially delivered** — Three console presets are available in PSX Graphic Style. N64 filtering remains planned. The existing turntable exports a 24-frame GIF. Character cards, audio and video formats remain planned.
- **Export scope** — Rigged GLB and Godot 4 ZIP exports include the selected skeleton, skin weights, textures and optional hair. Animation stays in the preview only.
- **Texture quality** — Foreground-aware lighting, edge protection, small cutout repairs and side seam exposure balancing are available. Optional GFPGAN restoration and LaMa masked repairs are available. Neural relighting, semantic clothing masks and reconstruction of unseen seams remain planned.

## 1. High-Impact Features to Add

### A. Next-Gen Texture & Face Quality
1. **AI Delighting / Shadow & Specular Removal (Flat Albedo Baking)**
   - **Problem**: Real webcam photos have directional room shadows (dark legs, nose shadows, overhead glare on glasses) baked permanently into the 3D texture, which fights the 3D viewport lighting.
   - **Feature**: Run an automatic **albedo/delighting pass** before baking so skin and clothing have even, studio-lit flat colors—letting the PSX vertex lighting in Three.js (or Unity/Godot/Unreal) light the character naturally.
2. **True 3D Facial Landmark UV Fitting (Auto-Warp Eyes/Mouth to Exact Sockets)**
   - **Feature**: Use 468-point MediaPipe FaceMesh landmarks on the front photo to gently align eyes, nose bridge, and mouth corners directly onto the rig's exact UV eye/mouth coordinates—eliminating manual scale/offset nudging even for different head shapes.
3. **Glasses & Beard Detection / Cleanup**
   - **Feature**: Detect glasses frames and facial hair so `denoise` and `edge_inset` never blur lenses/frames, plus an optional toggle for **modular low-poly 3D glasses** (PSX rectangular, round, shades) parented to the `Head` bone.
4. **Back-of-Shirt / Side-of-Body Seam Inpainting**
   - **Feature**: Use a lightweight local inpainting model to seamlessly fill underarm/side-torso seams and missing clothing folds between front and back photos instead of relying purely on Voronoi extrapolation.

### B. Character Customization & Modular Wardrobe
5. **Modular 3D Accessories & Hats**
   - **Feature**: Expand the `Head` / `Chest` modular GLB system beyond the 18 hairstyles to include PSX-style **hats/beanies/caps**, **glasses**, **backpacks**, and **jackets/hoodies** (all auto-fitted to the rig's skinned bounds and exported inside `.glb`).
6. **Body Proportion Sliders (Height, Shoulder Width, Build)**
   - **Feature**: Live bone-scale sliders (`Height`, `Shoulders`, `Torso`, `Legs`) driven directly from the user's detected MediaPipe proportions so the 3D character matches the user's real silhouette (short, tall, athletic, slim) automatically.
7. **3D Hair Physics / Secondary Bounce**
   - **Feature**: Add lightweight spring-bone / pendulum physics in Three.js for ponytails, pigtails, and long wavy hair during Walk/Run/Jump/WASD mode.

### C. Authentic PlayStation 1 (PSX) Rendering & Retro Modes
8. **True PSX Gouraud Vertex Lighting + Fog + Distance-Based Affine Toggle**
   - **Feature**: Add authentic per-vertex Gouraud shading, PS1 distance fog (`Silent Hill` / `Resident Evil` presets), CRT curvature + phosphor mask + VHS/composite bleed post-processing toggles.
9. **Console Era Presets (partially delivered)**
   - **Feature**: 1-click style presets:
     - **PS1 (1996)** — 128×128, RGB555, 4×4 Bayer, vertex snap 240p, affine UVs
     - **PS1 Hero / MGS (1998)** — 256×256 face-boosted, RGB555, subtle vertex snap
     - **N64 (1997, planned)** — 3-point bilinear filter, low-res mip look, smooth Gouraud
     - **Dreamcast / PS2 Early (2000)** — 256×256 crisp, 24-bit, no vertex jitter
10. **Retro Turntable & Character Select Screen Exporter**
    - **Feature**: Export a classic PS1 **"Character Select" MP4/WebM/GIF** with floating stats card, rotating pedestal, retro bitmap font name tag, and optional synth chime.

### D. Game Engine & Animation Pipeline
11. **Engine bundles (Godot 4 available, Unity / Unreal / Roblox / Blender planned)**
    - **Feature**: Export a ready-to-drop `.zip` containing:
      - Rigged `.glb` (with modular hair & baked 256×256 PSX texture)
      - Retain skin weights and rest pose without animation clips
      - Ready-made PSX shader material (`.gdshader` for Godot, `.shader` for Unity URP, `.blend` with PSX nodes)
12. **Custom Animation / Emote Importer + Webcam Live Puppet Mode**
    - **Feature**: Drag-and-drop any `.fbx`/`.bvh` Mixamo animation into the previewer, OR click **"Live Mirror"** to drive your PSX character in real time directly from your webcam using MediaPipe Pose!
13. **Multi-Character Scene / Party Viewer (From Gallery)**
    - **Feature**: Spawn 2–4 saved characters from your **Male & Female Gallery** into the same 3D PSX scene together (side-by-side lineup, group dance, or co-op showcase).

---

## 2. Best Open-Source AI Models & Tools to Integrate

All options below are **open-source / open-weights** and can run **100% locally** (NVIDIA CUDA, AMD/Intel DirectML/ROCm, Apple Metal, or CPU).

### Background Removal & Human Parsing
| Model / Tool | License | Why It Makes PSXME Better | Local Runtime |
|---|---|---|---|
| **BiRefNet-HR / BiRefNet-matting** | MIT | Even finer strand-level hair & edge alpha matting than `birefnet-portrait`. | ONNX / PyTorch |
| **RMBG-2.0 (BRIA)** | Source-available (non-commercial) / Apache alternatives | State-of-the-art foreground cutout on cluttered bedrooms and tricky lighting. | ONNX Runtime |
| **SCHP / SegFormer-B2 Human Parsing (`mattmdjaga/segformer_b2_clothes`)** | MIT / Apache-2.0 | **Game-changer**: Segments exact semantic parts (**hair, face, skin, upper-clothes, pants, shoes, bag, hat**). Lets PSXME strip hanging hair, bags, or hats cleanly *and* auto-color-match skin across neck/arms/legs! | ONNX / Transformers |
| **SAM 2.1 Tiny / MobileSAM** | Apache-2.0 | Interactive 1-click "erase this object" or "keep this jacket" brush in the Align preview when automatic cutout misses an edge. | ONNX / PyTorch |

### Face Detail, Restoration & Delighting
| Model / Tool | License | Why It Makes PSXME Better | Local Runtime |
|---|---|---|---|
| **CodeFormer** or **GFPGAN** | S-Lab / Apache-2.0 | Restores crisp facial detail on grainy/distant full-body webcam shots *before* PSX quantization—dramatically sharpening eyes, glasses, and lips without needing a close-up selfie! | ONNX / PyTorch |
| **IntrinsicAnything / RGB↔X (Albedo Delighting)** | Apache-2.0 / Research | Extracts pure **diffuse albedo** from a webcam photo—removing harsh room shadows, overhead glare, and dark lower legs before baking onto the 3D rig. | PyTorch / Diffusers |
| **InsightFace (2D106 / 3D68 landmarks)** | MIT | Ultra-stable 106-point face alignment + head-pose estimation for exact UV face locking even with glasses or beards. | ONNX Runtime |

### 3D Body, Pose & Hair Reconstruction
| Model / Tool | License | Why It Makes PSXME Better | Local Runtime |
|---|---|---|---|
| **RTMPose-L / DWPose** (OpenMMLab) | Apache-2.0 | Faster and significantly more accurate than MediaPipe on **back-facing poses, dark pants, and loose clothing**—fixing ankle/wrist jitter in the auto-capture booth. | ONNX Runtime (DirectML/CUDA/CoreML) |
| **4D-Humans (HMR 2.0) / SMPLer-X** | MIT / Academic | Estimates true 3D body shape & proportions from a single photo so PSXME can auto-adjust rig height, shoulder width, and build to match the user. | PyTorch |
| **Blender Python (`bpy`) Headless Pipeline** | GPL-3.0 | Already installed locally—can be used as an optional backend tool to auto-generate LODs, bake ambient occlusion into vertex colors, or export `.blend` + `.fbx` + `.glb` with skeletons and skin weights. | Local CLI |

### Seamless Inpainting & Seam Cleanup
| Model / Tool | License | Why It Makes PSXME Better | Local Runtime |
|---|---|---|---|
| **LaMa (Large Mask Inpainting, ONNX)** | Apache-2.0 | Available for hanging hair over shirts and enclosed cutout gaps. Runtime depends on local hardware. | ONNX Runtime (~200 MB) |

### Frontend, Shaders & Export Tools
| Tool / Library | License | Why It Makes PSXME Better |
|---|---|---|
| **Three.js `EffectComposer` + Custom PSX CRT/Dither Pass** | MIT | Authentic 240p screen-space Bayer dithering, scanlines, subtle RGB phosphor subpixels, and optional CRT barrel distortion. |
| **Kalidokit** | MIT | Drop-in JS solver that converts MediaPipe Pose/Face landmarks directly into bone rotations for **Live Webcam Puppet Mode**. |
| **FFmpeg.wasm** or local **FFmpeg** | LGPL / GPL | Fast, high-quality MP4/WebM/GIF turntable & gameplay clip export right from Play WASD mode. |

---

## 3. Recommended Implementation Priority (Biggest Bang for Buck)

1. **SegFormer clothing and hair parsing** could supply more precise masks for the existing LaMa pass.
2. **Face alignment evaluation** should compare GFPGAN strength settings across lighting conditions and rig variants before changing the default.
3. **RTMPose ONNX in the Auto-Capture Booth** — Rock-solid front & back tracking even in dim rooms or dark clothing, accelerated natively on DirectML/CUDA/Metal.
4. **Additional engine bundles with skeletons and PSX shaders** — Makes every PSXME character immediately playable in real indie games.
5. **Live Webcam Puppet Mode + Multi-Character Gallery Scene** — Huge fun factor for showcasing saved Male & Female scans together.
