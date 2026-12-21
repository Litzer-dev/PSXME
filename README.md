# PSXME — PSX Character Rig Texture Studio

> **Single Source of Truth:** See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete system architecture, rig coordinates, AI pipelines, GPU acceleration matrix, and API reference. **Keep `ARCHITECTURE.md` updated whenever any feature or mechanic changes.**

Turn front and back photos of a person into a PlayStation 1 era low-poly 3D character applied directly to `male_casual.fbx`.

## Features
- **Guided AI Webcam Auto-Capture**: Local MediaPipe Pose body tracking overlays your `male_casual.fbx` silhouette on your webcam and verifies full-body framing, front-vs-back facing direction, level A-pose, sharpness/lighting, and stillness before hands-free auto-capture.
- **3D-to-UV Photo Projection**: Parses `male_casual.fbx` and projects aligned front/back photos directly onto the rig's 256×256 UV layout with smooth side-seam blending and Voronoi foreground edge fill.
- **Automatic Background Cutout & Alignment**: Uses `rembg` to cut out the person and auto-fit them to the rig silhouette, with interactive drag/zoom/stretch controls.
- **Authentic PSX Style**: Downscale (`64×64` / `128×128` / `256×256`), 15-bit RGB555 quantization, 4×4 Bayer ordered dithering, and optional CLUT palettization.
- **Real-Time PSX 3D Viewer**: Three.js viewer with vertex snapping (PS1 jitter), affine texture warping, low-res pixelation (`180p`/`240p`/`360p`), CRT scanlines, and procedural rig animations (`Idle`, `Walk`, `Turntable`, `A-Pose`).
- **Exports**: Drop-in `man_tex.png` texture, rigged `.glb` model, 24-frame PSX turntable `.gif`, and `.png` screenshots.

## Quick Start
```bash
pip install -r requirements.txt
npm install
python run.py
```
Then open `http://127.0.0.1:8420`.
