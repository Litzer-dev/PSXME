# PSXME — PSX Character Rig Texture Studio

[Desktop preview](docs/studio-desktop.png) | [Mobile preview](docs/studio-mobile.png)

Select a rig under **Character**, then add photos or use Camera capture. **Appearance** groups Texture, Hair and Render controls. Use the expand icon beside Play WASD for focus view. **Export** opens the texture, rigged model, Godot, screenshot and turntable downloads.


> **Single Source of Truth:** See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete system architecture, rig coordinates, AI pipelines, GPU acceleration matrix, and API reference. **Keep `ARCHITECTURE.md` updated whenever any feature or mechanic changes.**

Turn front and back photos of a person into a PlayStation 1 era low-poly 3D character applied directly to `male_casual.fbx`.

## Features
- **Guided AI Webcam Auto-Capture**: Local MediaPipe Pose body tracking overlays your `male_casual.fbx` silhouette on your webcam and verifies full-body framing, front-vs-back facing direction, level A-pose, sharpness/lighting, and stillness before hands-free auto-capture.
- **3D-to-UV Photo Projection**: Parses `male_casual.fbx` and projects aligned front/back photos directly onto the rig's 256×256 UV layout with smooth side-seam blending and Voronoi foreground edge fill.
- **Automatic Background Cutout & Alignment**: Uses `rembg` to cut out the person and auto-fit them to the rig silhouette, with interactive drag/zoom/stretch controls.
- **Authentic PSX Style**: Downscale (`64×64` / `128×128` / `256×256`), 15-bit RGB555 quantization, 4×4 Bayer ordered dithering, and optional CLUT palettization.
- **Real-Time PSX 3D Viewer**: Three.js viewer with vertex snapping (PS1 jitter), affine texture warping, low-res pixelation (`180p`/`240p`/`360p`), CRT scanlines, and procedural rig animations (`Idle`, `Walk`, `Turntable`, `A-Pose`).
- **Exports**: Drop-in `man_tex.png` texture, rigged `.glb` model and Godot 4 bundle (skeleton and skin weights, no animation clips), 24-frame PSX turntable `.gif`, and `.png` screenshots.

## Quick Start
```bash
pip install -r requirements.txt
npm install
python run.py
```
Then open `http://127.0.0.1:8420`.

## Optional local texture models

Run `python install_texture_models.py` once to download and verify about 548 MB of ONNX weights. The models stay on this PC and are excluded from Git. Launch PSXME normally.

- **GFPGAN face restoration** blends generated detail into the center close-up or front photo. Start around 0.35 and compare with Off. Generated detail may change facial features.
- **LaMa clothing and gap repair** fills marked hanging hair and enclosed cutout holes. It skips open gaps between limbs.

Both options start off. Initial CPU processing can take several seconds. The status line below the controls reports which passes ran or fell back. Gallery scans keep the settings and original captures.
