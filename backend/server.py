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
from pydantic import BaseModel, Field

from .fbx_mesh import load_rig_mesh
from .gallery_store import (
    delete_scan,
    get_thumb_bytes,
    list_scans,
    load_scan_assets,
    save_scan,
    update_scan_meta,
)
from .hair_sculpt import estimate_hair_profile
from .hardware import HARDWARE
from .mixamo_fbx_export import convert_glb_to_mixamo_fbx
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


@app.middleware("http")
async def no_cache_frontend(request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static/") or path.startswith("/assets/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response

# Character Rig Catalog: PSX Male Pack (4), PSX Female Pack (4), plus legacy male_casual
RIG_CATALOG: dict[str, dict] = {
    "male_casual": {
        "id": "male_casual",
        "label": "Classic Male",
        "gender": "male",
        "fbx_rel": "male_casual.fbx",
        "geometry_name": None,
        "mesh_name": "male_player",
        "default_tex_rel": "man_tex.png",
        "rotate_x_neg90": False,
    },
    "male_1": {
        "id": "male_1",
        "label": "Male 1",
        "gender": "male",
        "fbx_rel": "packs/male/PSX_Male_Character_Pack.fbx",
        "geometry_name": "Cube.001",
        "mesh_name": "Male_1",
        "default_tex_rel": "packs/male/Character_1.png",
        "rotate_x_neg90": True,
    },
    "male_2": {
        "id": "male_2",
        "label": "Male 2",
        "gender": "male",
        "fbx_rel": "packs/male/PSX_Male_Character_Pack.fbx",
        "geometry_name": "Cube.002",
        "mesh_name": "Male_2",
        "default_tex_rel": "packs/male/Character_2.png",
        "rotate_x_neg90": True,
    },
    "male_3": {
        "id": "male_3",
        "label": "Male 3",
        "gender": "male",
        "fbx_rel": "packs/male/PSX_Male_Character_Pack.fbx",
        "geometry_name": "Cube.003",
        "mesh_name": "Male_3",
        "default_tex_rel": "packs/male/Character_3.png",
        "rotate_x_neg90": True,
    },
    "male_4": {
        "id": "male_4",
        "label": "Male 4",
        "gender": "male",
        "fbx_rel": "packs/male/PSX_Male_Character_Pack.fbx",
        "geometry_name": "Cube.004",
        "mesh_name": "Male_4",
        "default_tex_rel": "packs/male/Character_4.png",
        "rotate_x_neg90": True,
    },
    "female_1": {
        "id": "female_1",
        "label": "Female 1",
        "gender": "female",
        "fbx_rel": "packs/female/PSX Female Pack.fbx",
        "geometry_name": "Cube.002",
        "mesh_name": "Woman_1",
        "default_tex_rel": "packs/female/Woman_1.png",
        "rotate_x_neg90": True,
    },
    "female_2": {
        "id": "female_2",
        "label": "Female 2",
        "gender": "female",
        "fbx_rel": "packs/female/PSX Female Pack.fbx",
        "geometry_name": "Cube.003",
        "mesh_name": "Woman_2",
        "default_tex_rel": "packs/female/Woman_2.png",
        "rotate_x_neg90": True,
    },
    "female_3": {
        "id": "female_3",
        "label": "Female 3",
        "gender": "female",
        "fbx_rel": "packs/female/PSX Female Pack.fbx",
        "geometry_name": "Cube.004",
        "mesh_name": "Woman_3",
        "default_tex_rel": "packs/female/Woman_3.png",
        "rotate_x_neg90": True,
    },
    "female_4": {
        "id": "female_4",
        "label": "Female 4",
        "gender": "female",
        "fbx_rel": "packs/female/PSX Female Pack.fbx",
        "geometry_name": "Cube.001",
        "mesh_name": "Woman_4",
        "default_tex_rel": "packs/female/Woman_4.png",
        "rotate_x_neg90": True,
    },
}
DEFAULT_RIG_ID = "male_1"

# Lazy-loaded rig cache: rig_id -> (RigMeshData, {"front": png_bytes, "back": png_bytes})
_RIG_CACHE: dict[str, tuple] = {}

# In-memory photo cache: photo_id -> {"rgba": np.ndarray, "landmarks": dict}
PHOTO_STORE: dict[str, dict] = {}
MAX_CACHED_PHOTOS = 24


def _rgba_to_png_bytes(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def get_rig(rig_id: str | None = None):
    key = rig_id if rig_id in RIG_CATALOG else DEFAULT_RIG_ID
    if key not in _RIG_CACHE:
        spec = RIG_CATALOG[key]
        rig_data = load_rig_mesh(
            ASSETS_DIR / spec["fbx_rel"],
            geometry_name=spec["geometry_name"],
            rotate_x_neg90=spec["rotate_x_neg90"],
            normalize_height=1.73,
        )
        sil = {
            "front": _rgba_to_png_bytes(rig_data.front_silhouette),
            "back": _rgba_to_png_bytes(rig_data.back_silhouette),
        }
        _RIG_CACHE[key] = (rig_data, sil)
    return _RIG_CACHE[key]


# Preload default rig at startup
get_rig(DEFAULT_RIG_ID)


class AlignModel(BaseModel):
    scale: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    stretch_x: float = 1.0
    flip_x: bool = False
    pose_warp: float = 0.75


class StyleModel(BaseModel):
    face_restore: float = Field(default=0.0, ge=0, le=1)
    ai_repair: bool = False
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
    rig_id: str = DEFAULT_RIG_ID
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


class HairSettings(BaseModel):
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    manual: bool = False
    height: float = Field(ge=0.8, le=1.35)
    width: float = Field(ge=0.8, le=1.35)
    offset: float = Field(ge=-0.08, le=0.08)


class GallerySaveRequest(BaseModel):
    scan_id: Optional[str] = None
    name: str = "My PSX Scan"
    gender: str = "male"
    rig_id: str = DEFAULT_RIG_ID
    front_id: Optional[str] = None
    back_id: Optional[str] = None
    face_id: Optional[str] = None
    face_views: dict[str, str] = {}
    front_align: AlignModel = AlignModel()
    back_align: AlignModel = AlignModel()
    style: StyleModel = StyleModel()
    hair_style: str = "auto"
    hair_settings: Optional[HairSettings] = None
    thumb_data_url: Optional[str] = None


class GalleryPatchRequest(BaseModel):
    name: Optional[str] = None
    gender: Optional[str] = None


@app.get("/api/system/hardware")
def get_hardware_info():
    return HARDWARE.to_dict()


@app.get("/api/rig/info")
def get_rig_info(rig_id: str = DEFAULT_RIG_ID):
    key = rig_id if rig_id in RIG_CATALOG else DEFAULT_RIG_ID
    spec = RIG_CATALOG[key]
    rig_data, _ = get_rig(key)
    from urllib.parse import quote
    fbx_url = "/assets/" + quote(spec["fbx_rel"]) + f"?v={BOOT_ID}"
    tex_url = "/assets/" + quote(spec["default_tex_rel"]) + f"?v={BOOT_ID}"
    return {
        "rig_id": key,
        "rig_name": spec["label"],
        "gender": spec["gender"],
        "mesh_name": spec["mesh_name"],
        "vertices": int(len(rig_data.vertices)),
        "triangles": int(len(rig_data.triangles)),
        "bounds": rig_data.rig_bounds,
        "hardware": HARDWARE.to_dict(),
        "fbx_url": fbx_url,
        "default_texture_url": tex_url,
        "silhouette_front_url": f"/api/rig/silhouette/front?rig_id={key}&v={BOOT_ID}",
        "silhouette_back_url": f"/api/rig/silhouette/back?rig_id={key}&v={BOOT_ID}",
        "catalog": [
            {"id": v["id"], "label": v["label"], "gender": v["gender"]}
            for v in RIG_CATALOG.values()
        ],
    }


@app.get("/api/rig/silhouette/{side}")
def get_silhouette(side: str, rig_id: str = DEFAULT_RIG_ID):
    _, sil = get_rig(rig_id)
    if side not in sil:
        raise HTTPException(status_code=404, detail="Side must be 'front' or 'back'")
    return Response(content=sil[side], media_type="image/png")


def _rig_profile(rig_id: str | None) -> str:
    return "classic" if rig_id == "male_casual" else "pack"


def _store_and_align_photo(
    raw_bytes: bytes, side: str, remove_bg: bool, cutout_model: str, rig_id: str = DEFAULT_RIG_ID
) -> dict:
    try:
        rgba = load_and_segment_photo(raw_bytes, remove_bg=remove_bg, cutout_model=cutout_model)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    rig_data, _ = get_rig(rig_id)
    landmarks = detect_photo_landmarks(rgba)
    is_back = side == "back"
    auto_align = compute_auto_align(
        rgba, rig_data.rig_bounds, landmarks=landmarks, is_back=is_back, rig_profile=_rig_profile(rig_id)
    )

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

    profile = _rig_profile(req.rig_id)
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
            rig_profile=profile,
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
            rig_profile=profile,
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
        face_restore=req.style.face_restore,
        ai_repair=req.style.ai_repair,
    )

    face_entry = PHOTO_STORE.get(req.face_id) if req.face_id else None
    face_rgba = face_entry["rgba"] if face_entry is not None else None

    face_views_rgba: dict[str, np.ndarray] = {}
    for angle_key, pid in (req.face_views or {}).items():
        ent = PHOTO_STORE.get(pid)
        if ent is not None:
            face_views_rgba[angle_key] = ent["rgba"]

    rig_data, _ = get_rig(req.rig_id)
    ai_status = set()
    baked_rgba = bake_psx_texture(
        rig_data,
        front_canvas,
        back_canvas,
        style,
        face_closeup_rgba=face_rgba,
        face_views=face_views_rgba,
        ai_status=ai_status,
    )
    png_bytes = _rgba_to_png_bytes(baked_rgba)
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Content-Disposition": 'inline; filename="man_tex.png"', "X-Texture-AI": ", ".join(sorted(ai_status))},
    )


@app.get("/api/hair/catalog")
def get_hair_catalog():
    hair_dir = ASSETS_DIR / "hairstyles"
    items = []
    if hair_dir.exists():
        for glb in sorted(hair_dir.glob("*.glb")):
            stem = glb.stem
            # Pretty label: Hair_13_Bob_Cut -> Bob Cut
            parts = stem.split("_")
            label = " ".join(parts[2:]) if len(parts) >= 3 and parts[0] == "Hair" else stem.replace("_", " ")
            items.append({
                "id": stem,
                "label": label,
                "glb_url": f"/assets/hairstyles/{glb.name}",
            })
    return {"items": items}


@app.post("/api/hair/fit")
def fit_hair_mesh(req: BakeRequest):
    front_entry = PHOTO_STORE.get(req.front_id) if req.front_id else None
    back_entry = PHOTO_STORE.get(req.back_id) if req.back_id else None

    profile = _rig_profile(req.rig_id)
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
            rig_profile=profile,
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
            rig_profile=profile,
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


@app.get("/api/gallery")
def api_gallery_list(gender: Optional[str] = None):
    items = list_scans(gender=gender)
    all_items = list_scans(gender=None) if gender else items
    counts = {
        "male": sum(1 for x in all_items if x.get("gender") == "male"),
        "female": sum(1 for x in all_items if x.get("gender") == "female"),
        "total": len(all_items),
    }
    return {"items": items, "counts": counts}


@app.post("/api/gallery/save")
def api_gallery_save(req: GallerySaveRequest):
    ids = [req.front_id, req.back_id, req.face_id, *req.face_views.values()]
    if any(pid and pid not in PHOTO_STORE for pid in ids):
        raise HTTPException(status_code=409, detail="Photo session expired. Reload the scan or upload photos again.")
    front_entry = PHOTO_STORE.get(req.front_id) if req.front_id else None
    back_entry = PHOTO_STORE.get(req.back_id) if req.back_id else None
    face_entry = PHOTO_STORE.get(req.face_id) if req.face_id else None
    if front_entry is None and back_entry is None:
        raise HTTPException(status_code=400, detail="Capture or upload at least one photo before saving.")

    face_views_rgba: dict[str, np.ndarray] = {}
    for angle, pid in (req.face_views or {}).items():
        ent = PHOTO_STORE.get(pid)
        if ent is not None:
            face_views_rgba[angle] = ent["rgba"]

    spec = RIG_CATALOG.get(req.rig_id, RIG_CATALOG[DEFAULT_RIG_ID])
    gender = req.gender if req.gender in ("male", "female") else spec["gender"]

    meta = save_scan(
        name=req.name,
        gender=gender,
        rig_id=req.rig_id,
        front_rgba=front_entry["rgba"] if front_entry else None,
        back_rgba=back_entry["rgba"] if back_entry else None,
        face_rgba=face_entry["rgba"] if face_entry else None,
        face_views_rgba=face_views_rgba,
        front_align=req.front_align.model_dump(),
        back_align=req.back_align.model_dump(),
        style=req.style.model_dump(),
        hair_style=req.hair_style,
        hair_settings=req.hair_settings.model_dump() if req.hair_settings else None,
        thumb_data_url=req.thumb_data_url,
        scan_id=req.scan_id,
    )
    return meta


@app.post("/api/gallery/{scan_id}/load")
def api_gallery_load(scan_id: str):
    loaded = load_scan_assets(scan_id)
    if loaded is None:
        raise HTTPException(status_code=404, detail="Scan not found")
    meta, photos, face_views = loaded

    def _cache_rgba(rgba: np.ndarray | None, detect_pose: bool = False) -> str | None:
        if rgba is None:
            return None
        if len(PHOTO_STORE) >= MAX_CACHED_PHOTOS:
            PHOTO_STORE.pop(next(iter(PHOTO_STORE)), None)
        pid = uuid.uuid4().hex[:12]
        lms = detect_photo_landmarks(rgba) if detect_pose else {}
        PHOTO_STORE[pid] = {"rgba": rgba, "landmarks": lms}
        return pid

    front_id = _cache_rgba(photos["front"], detect_pose=True)
    back_id = _cache_rgba(photos["back"], detect_pose=True)
    face_id = _cache_rgba(photos["face"], detect_pose=False)
    fv_ids = {}
    for angle, arr in face_views.items():
        pid = _cache_rgba(arr, detect_pose=False)
        if pid:
            fv_ids[angle] = pid

    return {
        "meta": meta,
        "front_id": front_id,
        "back_id": back_id,
        "face_id": face_id,
        "face_views": fv_ids,
        "front_preview_url": f"/api/photo/{front_id}/preview" if front_id else None,
        "back_preview_url": f"/api/photo/{back_id}/preview" if back_id else None,
    }


@app.get("/api/gallery/{scan_id}/thumb")
def api_gallery_thumb(scan_id: str):
    raw = get_thumb_bytes(scan_id)
    if raw is None:
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    return Response(content=raw, media_type="image/png")


@app.patch("/api/gallery/{scan_id}")
def api_gallery_patch(scan_id: str, req: GalleryPatchRequest):
    meta = update_scan_meta(scan_id, name=req.name, gender=req.gender)
    if meta is None:
        raise HTTPException(status_code=404, detail="Scan not found")
    return meta


@app.delete("/api/gallery/{scan_id}")
def api_gallery_delete(scan_id: str):
    if not delete_scan(scan_id):
        raise HTTPException(status_code=404, detail="Scan not found")
    return {"deleted": True, "id": scan_id}


@app.post("/api/export/mixamo-fbx")
async def export_mixamo_fbx(file: UploadFile = File(...)):
    glb_bytes = await file.read()
    if not glb_bytes:
        raise HTTPException(status_code=400, detail="Empty GLB payload.")
    try:
        fbx_bytes = convert_glb_to_mixamo_fbx(glb_bytes)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return Response(
        content=fbx_bytes,
        media_type="application/octet-stream",
        headers={"Content-Disposition": 'attachment; filename="psxme_mixamo_rgbmocap.fbx"'},
    )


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


BOOT_ID = uuid.uuid4().hex[:8]


@app.get("/")
def serve_index():
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    html = html.replace('href="/static/styles.css"', f'href="/static/styles.css?v={BOOT_ID}"')
    html = html.replace('src="/static/app.js"', f'src="/static/app.js?v={BOOT_ID}"')
    return Response(
        content=html,
        media_type="text/html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )
