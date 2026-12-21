"""FastAPI backend for PSXME: photo segmentation, alignment, 3D UV baking, and GIF export."""

from __future__ import annotations

import base64
import io
import os
import uuid
import warnings
from pathlib import Path
from typing import Optional

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from .fbx_mesh import load_rig_mesh
from .hair_sculpt import estimate_hair_profile
from .hardware import HARDWARE
from .photo_prep import (
    DEFAULT_CUTOUT_MODEL,
    AlignParams,
    compute_auto_align,
    detect_photo_landmarks,
    load_and_crop_face_closeup,
    load_and_segment_photo,
    render_aligned_canvas,
)
from .pose_tracker import analyze_camera_frame, analyze_face_frame, pick_sharpest_frame
from .psx_baker import PSXStyleParams, bake_psx_texture

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
FRONTEND_DIR = ROOT_DIR / "frontend"
THREE_DIR = ROOT_DIR / "node_modules" / "three"

app = FastAPI(title="PSXME — PSX Character Rig Texture Studio")

# Load rig mesh & precompute UV-to-3D lookup tables at startup
RIG = load_rig_mesh(ASSETS_DIR / "male_casual.fbx")

# In-memory photo cache: photo_id -> {"rgba": np.ndarray, "landmarks": dict}
PHOTO_STORE: dict[str, dict] = {}
MAX_CACHED_PHOTOS = 24


def _rgba_to_png_bytes(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


SILHOUETTE_PNG = {
    "front": _rgba_to_png_bytes(RIG.front_silhouette),
    "back": _rgba_to_png_bytes(RIG.back_silhouette),
}


class AlignModel(BaseModel):
    scale: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    stretch_x: float = 1.0
    flip_x: bool = False
    pose_warp: float = 0.75


class StyleModel(BaseModel):
    tex_res: int = 128
    color_bits: int = 5
    dither_strength: float = 1.0
    palette_colors: int = 0
    contrast: float = 1.10
    saturation: float = 1.08
    sharpen: float = 0.70
    seam_blend: float = 0.25
    shadow_lift: float = 0.38
    edge_inset: int = 6
    face_boost: float = 0.65
    denoise: float = 0.40


class BakeRequest(BaseModel):
    front_id: Optional[str] = None
    back_id: Optional[str] = None
    face_id: Optional[str] = None
    face_views: dict[str, str] = {}
    hair_style: str = "auto"
    front_align: AlignModel = AlignModel()
    back_align: AlignModel = AlignModel()
    style: StyleModel = StyleModel()


class GifExportRequest(BaseModel):
    frames: list[str]
    fps: int = 12


@app.get("/api/system/hardware")
def get_hardware_info():
    return HARDWARE.to_dict()


@app.get("/api/rig/info")
def get_rig_info():
    return {
        "rig_name": "male_casual.fbx",
        "vertices": int(len(RIG.vertices)),
        "triangles": int(len(RIG.triangles)),
        "bounds": RIG.rig_bounds,
        "hardware": HARDWARE.to_dict(),
        "fbx_url": "/assets/male_casual.fbx",
        "default_texture_url": "/assets/man_tex.png",
        "silhouette_front_url": "/api/rig/silhouette/front",
        "silhouette_back_url": "/api/rig/silhouette/back",
    }


@app.get("/api/rig/silhouette/{side}")
def get_silhouette(side: str):
    if side not in SILHOUETTE_PNG:
        raise HTTPException(status_code=404, detail="Side must be 'front' or 'back'")
    return Response(content=SILHOUETTE_PNG[side], media_type="image/png")


def _store_and_align_photo(raw_bytes: bytes, side: str, remove_bg: bool, cutout_model: str) -> dict:
    try:
        rgba = load_and_segment_photo(raw_bytes, remove_bg=remove_bg, cutout_model=cutout_model)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    landmarks = detect_photo_landmarks(rgba)
    is_back = side == "back"
    auto_align = compute_auto_align(rgba, RIG.rig_bounds, landmarks=landmarks, is_back=is_back)

    if len(PHOTO_STORE) >= MAX_CACHED_PHOTOS:
        oldest_key = next(iter(PHOTO_STORE))
        PHOTO_STORE.pop(oldest_key, None)

    photo_id = uuid.uuid4().hex[:12]
    PHOTO_STORE[photo_id] = {"rgba": rgba, "landmarks": landmarks}

    return {
        "photo_id": photo_id,
        "side": side,
        "width": int(rgba.shape[1]),
        "height": int(rgba.shape[0]),
        "pose_detected": bool(landmarks),
        "preview_url": f"/api/photo/{photo_id}/preview",
        "align": {
            "scale": round(auto_align.scale, 4),
            "offset_x": round(auto_align.offset_x, 4),
            "offset_y": round(auto_align.offset_y, 4),
            "stretch_x": round(auto_align.stretch_x, 4),
            "flip_x": auto_align.flip_x,
            "pose_warp": round(auto_align.pose_warp, 2),
        },
    }


@app.post("/api/photo/upload")
async def upload_photo(
    side: str = Form(...),
    remove_bg: bool = Form(True),
    cutout_model: str = Form(DEFAULT_CUTOUT_MODEL),
    file: UploadFile = File(...),
):
    if side not in ("front", "back", "face"):
        raise HTTPException(status_code=400, detail="side must be 'front', 'back', or 'face'")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    if side == "face":
        try:
            rgba = load_and_crop_face_closeup(raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode face image: {exc}") from exc
        if len(PHOTO_STORE) >= MAX_CACHED_PHOTOS:
            PHOTO_STORE.pop(next(iter(PHOTO_STORE)), None)
        photo_id = uuid.uuid4().hex[:12]
        PHOTO_STORE[photo_id] = {"rgba": rgba, "landmarks": {}}
        return {
            "photo_id": photo_id,
            "side": "face",
            "width": int(rgba.shape[1]),
            "height": int(rgba.shape[0]),
            "pose_detected": True,
            "preview_url": f"/api/photo/{photo_id}/preview",
        }

    return _store_and_align_photo(raw_bytes, side, remove_bg, cutout_model)


FACE_SIDES = {"face": "center", "face_center": "center", "face_left": "left", "face_right": "right", "face_up": "up"}


@app.post("/api/camera/burst-upload")
async def burst_upload_photo(
    side: str = Form(...),
    remove_bg: bool = Form(True),
    cutout_model: str = Form(DEFAULT_CUTOUT_MODEL),
    files: list[UploadFile] = File(...),
):
    if side not in ("front", "back") and side not in FACE_SIDES:
        raise HTTPException(status_code=400, detail="Unsupported side")
    frames_bytes = [await f.read() for f in files]
    frames_bytes = [b for b in frames_bytes if b]
    if not frames_bytes:
        raise HTTPException(status_code=400, detail="No burst frames provided")

    best_bytes, sharpness = pick_sharpest_frame(frames_bytes)
    if side in FACE_SIDES:
        angle = FACE_SIDES[side]
        rgba = load_and_crop_face_closeup(best_bytes, angle=angle)
        if len(PHOTO_STORE) >= MAX_CACHED_PHOTOS:
            PHOTO_STORE.pop(next(iter(PHOTO_STORE)), None)
        photo_id = uuid.uuid4().hex[:12]
        PHOTO_STORE[photo_id] = {"rgba": rgba, "landmarks": {}}
        return {
            "photo_id": photo_id,
            "side": side,
            "angle": angle,
            "width": int(rgba.shape[1]),
            "height": int(rgba.shape[0]),
            "pose_detected": True,
            "preview_url": f"/api/photo/{photo_id}/preview",
            "burst_count": len(frames_bytes),
            "sharpness": round(sharpness, 1),
        }

    result = _store_and_align_photo(best_bytes, side, remove_bg, cutout_model)
    result["burst_count"] = len(frames_bytes)
    result["sharpness"] = round(sharpness, 1)
    return result


@app.get("/api/photo/{photo_id}/preview")
def get_photo_preview(photo_id: str):
    entry = PHOTO_STORE.get(photo_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Photo not found")
    return Response(content=_rgba_to_png_bytes(entry["rgba"]), media_type="image/png")


@app.post("/api/bake")
def bake_texture(req: BakeRequest):
    front_entry = PHOTO_STORE.get(req.front_id) if req.front_id else None
    back_entry = PHOTO_STORE.get(req.back_id) if req.back_id else None

    if front_entry is None and back_entry is None:
        raise HTTPException(status_code=400, detail="Upload at least a front or back photo first.")

    front_canvas = None
    if front_entry is not None:
        front_canvas = render_aligned_canvas(
            front_entry["rgba"],
            AlignParams(
                scale=req.front_align.scale,
                offset_x=req.front_align.offset_x,
                offset_y=req.front_align.offset_y,
                stretch_x=req.front_align.stretch_x,
                flip_x=req.front_align.flip_x,
                pose_warp=req.front_align.pose_warp,
            ),
            landmarks=front_entry["landmarks"],
            is_back=False,
        )

    back_canvas = None
    if back_entry is not None:
        back_canvas = render_aligned_canvas(
            back_entry["rgba"],
            AlignParams(
                scale=req.back_align.scale,
                offset_x=req.back_align.offset_x,
                offset_y=req.back_align.offset_y,
                stretch_x=req.back_align.stretch_x,
                flip_x=req.back_align.flip_x,
                pose_warp=req.back_align.pose_warp,
            ),
            landmarks=back_entry["landmarks"],
            is_back=True,
        )

    style = PSXStyleParams(
        tex_res=req.style.tex_res,
        color_bits=req.style.color_bits,
        dither_strength=req.style.dither_strength,
        palette_colors=req.style.palette_colors,
        contrast=req.style.contrast,
        saturation=req.style.saturation,
        sharpen=req.style.sharpen,
        seam_blend=req.style.seam_blend,
        shadow_lift=req.style.shadow_lift,
        edge_inset=req.style.edge_inset,
        face_boost=req.style.face_boost,
        denoise=req.style.denoise,
    )

    face_entry = PHOTO_STORE.get(req.face_id) if req.face_id else None
    face_rgba = face_entry["rgba"] if face_entry is not None else None

    face_views_rgba: dict[str, np.ndarray] = {}
    for angle_key, pid in (req.face_views or {}).items():
        ent = PHOTO_STORE.get(pid)
        if ent is not None:
            face_views_rgba[angle_key] = ent["rgba"]

    baked_rgba = bake_psx_texture(
        RIG,
        front_canvas,
        back_canvas,
        style,
        face_closeup_rgba=face_rgba,
        face_views=face_views_rgba,
    )
    png_bytes = _rgba_to_png_bytes(baked_rgba)
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Content-Disposition": 'inline; filename="man_tex.png"'},
    )


@app.post("/api/hair/fit")
def fit_hair_mesh(req: BakeRequest):
    front_entry = PHOTO_STORE.get(req.front_id) if req.front_id else None
    back_entry = PHOTO_STORE.get(req.back_id) if req.back_id else None

    front_canvas = None
    if front_entry is not None:
        front_canvas = render_aligned_canvas(
            front_entry["rgba"],
            AlignParams(
                scale=req.front_align.scale,
                offset_x=req.front_align.offset_x,
                offset_y=req.front_align.offset_y,
                stretch_x=req.front_align.stretch_x,
                flip_x=req.front_align.flip_x,
                pose_warp=req.front_align.pose_warp,
            ),
            landmarks=front_entry["landmarks"],
            is_back=False,
        )

    back_canvas = None
    if back_entry is not None:
        back_canvas = render_aligned_canvas(
            back_entry["rgba"],
            AlignParams(
                scale=req.back_align.scale,
                offset_x=req.back_align.offset_x,
                offset_y=req.back_align.offset_y,
                stretch_x=req.back_align.stretch_x,
                flip_x=req.back_align.flip_x,
                pose_warp=req.back_align.pose_warp,
            ),
            landmarks=back_entry["landmarks"],
            is_back=True,
        )

    return estimate_hair_profile(front_canvas, back_canvas, requested_style=req.hair_style)


@app.post("/api/camera/analyze")
async def camera_analyze(
    target_side: str = Form("front"),
    session_id: str = Form("default"),
    file: UploadFile = File(...),
):
    if target_side not in ("front", "back") and target_side not in FACE_SIDES:
        raise HTTPException(status_code=400, detail="Unsupported target_side")
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode camera frame")
    if target_side in FACE_SIDES:
        return analyze_face_frame(frame, target_angle=FACE_SIDES[target_side], session_id=session_id)
    return analyze_camera_frame(frame, target_side=target_side, session_id=session_id)


@app.post("/api/export/gif")
def export_turntable_gif(req: GifExportRequest):
    if not req.frames or len(req.frames) > 72:
        raise HTTPException(status_code=400, detail="Expected 1..72 frames for GIF export.")

    pil_frames: list[Image.Image] = []
    for data_url in req.frames:
        b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
        img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        # Palette-quantize each frame cleanly for crisp retro GIF output
        pil_frames.append(img.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))

    fps = max(4, min(30, int(req.fps)))
    duration_ms = int(round(1000 / fps))

    buf = io.BytesIO()
    pil_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return Response(
        content=buf.getvalue(),
        media_type="image/gif",
        headers={"Content-Disposition": 'attachment; filename="psxme_turntable.gif"'},
    )


# Mount static assets
app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")
if THREE_DIR.exists():
    app.mount("/vendor/three", StaticFiles(directory=str(THREE_DIR)), name="three")
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))
