"""MediaPipe Hair Segmenter analysis + clean tapered low-poly PSX hairstyle mesh presets."""

from __future__ import annotations

import math
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .fbx_mesh import CANVAS_H, CANVAS_W, PROJ_X_MAX, PROJ_X_MIN, PROJ_Y_MAX, PROJ_Y_MIN, world_to_canvas

ROOT_DIR = Path(__file__).resolve().parent.parent
HAIR_MODEL_PATH = ROOT_DIR / "models" / "hair_segmenter.tflite"
HAIR_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "hair_segmenter/float32/latest/hair_segmenter.tflite"
)

_HAIR_SEGMENTER = None

SKULL_CENTER_Y = 1.590
SKULL_CENTER_Z = -0.008
SKULL_CROWN_Y = 1.726
SKULL_HALF_W = 0.088


def _get_hair_segmenter():
    global _HAIR_SEGMENTER
    if _HAIR_SEGMENTER is None:
        HAIR_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        if not HAIR_MODEL_PATH.exists():
            urllib.request.urlretrieve(HAIR_MODEL_URL, HAIR_MODEL_PATH)
        opts = vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=HAIR_MODEL_PATH.read_bytes()),
            output_category_mask=False,
            output_confidence_masks=True,
        )
        _HAIR_SEGMENTER = vision.ImageSegmenter.create_from_options(opts)
    return _HAIR_SEGMENTER


def _canvas_y_to_world(py: float) -> float:
    v = 1.0 - (py / (CANVAS_H - 1.0))
    return PROJ_Y_MIN + v * (PROJ_Y_MAX - PROJ_Y_MIN)


def _canvas_x_to_world(px: float) -> float:
    u = px / (CANVAS_W - 1.0)
    return PROJ_X_MIN + u * (PROJ_X_MAX - PROJ_X_MIN)


def _segment_hair_on_canvas(canvas_rgba: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Run MediaPipe Hair Segmenter on a tight head crop of the aligned 768x1536 canvas."""
    px_l, py_hi = world_to_canvas(np.array([-0.28]), np.array([1.84]))
    px_r, py_lo = world_to_canvas(np.array([0.28]), np.array([1.30]))
    x0 = int(np.clip(round(float(px_l[0])), 0, CANVAS_W - 1))
    x1 = int(np.clip(round(float(px_r[0])), x0 + 16, CANVAS_W))
    y0 = int(np.clip(round(float(py_hi[0])), 0, CANVAS_H - 1))
    y1 = int(np.clip(round(float(py_lo[0])), y0 + 16, CANVAS_H))

    crop_rgba = canvas_rgba[y0:y1, x0:x1]
    alpha_f = crop_rgba[:, :, 3:4].astype(np.float32) / 255.0
    crop_rgb = np.round(crop_rgba[:, :, :3].astype(np.float32) * alpha_f + 160.0 * (1.0 - alpha_f)).astype(np.uint8)

    ch, cw = crop_rgb.shape[:2]
    small_rgb = cv2.resize(crop_rgb, (256, 256), interpolation=cv2.INTER_AREA)

    seg = _get_hair_segmenter()
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)
    res = seg.segment(mp_img)
    conf_small = res.confidence_masks[1].numpy_view().copy()
    conf = cv2.resize(conf_small, (cw, ch), interpolation=cv2.INTER_LINEAR)

    fg_mask = crop_rgba[:, :, 3] > 90
    hair_crop_mask = (conf > 0.48) & fg_mask

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    hair_crop_mask = cv2.morphologyEx(hair_crop_mask.astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    hair_crop_mask = cv2.morphologyEx(hair_crop_mask.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0

    full_mask = np.zeros((CANVAS_H, CANVAS_W), dtype=bool)
    full_mask[y0:y1, x0:x1] = hair_crop_mask

    if np.count_nonzero(hair_crop_mask) >= 30:
        hair_pixels = crop_rgba[:, :, :3][hair_crop_mask]
        med = np.median(hair_pixels, axis=0)
        hair_color = (int(med[0]), int(med[1]), int(med[2]))
    else:
        hair_color = (48, 36, 28)

    return full_mask, hair_color


def _add_tapered_lock(
    verts: list[float],
    uvs: list[float],
    indices: list[int],
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    w0: float,
    w1: float,
    thickness: float = 0.012,
):
    """Add a 3D tapered low-poly PSX hair lock (diamond cross-section tapering to a clean tip)."""
    base_idx = len(verts) // 3
    # Compute side & outward axes perpendicular to the lock direction
    d01 = p1 - p0
    d01_n = d01 / max(float(np.linalg.norm(d01)), 1e-5)
    out0 = p0 - np.array([0.0, SKULL_CENTER_Y, SKULL_CENTER_Z], dtype=np.float32)
    out0 /= max(float(np.linalg.norm(out0)), 1e-5)
    side = np.cross(d01_n, out0)
    side_len = float(np.linalg.norm(side))
    if side_len < 1e-4:
        side = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        side /= side_len
    out = np.cross(side, d01_n)
    out /= max(float(np.linalg.norm(out)), 1e-5)

    # Ring 0 (root): 4 verts (left, outer, right, inner)
    r0 = [p0 - side * w0, p0 + out * thickness, p0 + side * w0, p0 - out * (thickness * 0.4)]
    # Ring 1 (mid): 4 verts
    r1 = [p1 - side * w1, p1 + out * (thickness * 0.9), p1 + side * w1, p1 - out * (thickness * 0.35)]
    # Tip: 1 apex vertex
    pts = r0 + r1 + [p2]
    uv_pts = [
        (0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.5, 0.0),
        (0.1, 0.55), (0.5, 0.55), (0.9, 0.55), (0.5, 0.55),
        (0.5, 1.0),
    ]
    for p, uv in zip(pts, uv_pts):
        verts.extend([round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 5)])
        uvs.extend([uv[0], uv[1]])

    # Connect ring 0 -> ring 1
    for k in range(4):
        kn = (k + 1) % 4
        a, b = base_idx + k, base_idx + kn
        c, d = base_idx + 4 + k, base_idx + 4 + kn
        indices.extend([a, b, d, a, d, c])
    # Connect ring 1 -> tip
    tip = base_idx + 8
    for k in range(4):
        kn = (k + 1) % 4
        indices.extend([base_idx + 4 + k, base_idx + 4 + kn, tip])


def build_hair_preset_mesh(style: str) -> dict | None:
    """Build a clean, tapered low-poly PSX hairstyle mesh (no flat beanie cutoff, never covers eyes)."""
    if style == "none":
        return None

    verts: list[float] = []
    uvs: list[float] = []
    indices: list[int] = []

    if style == "spiky":
        # Short textured / spiky PSX locks across the crown & bangs
        tufts = [
            # (root_x, root_y, root_z, tip_dx, tip_dy, tip_dz, width)
            (0.00, 1.71, 0.03, 0.00, 0.042, 0.025, 0.026),
            (-0.035, 1.70, 0.03, -0.018, 0.038, 0.022, 0.024),
            (0.035, 1.70, 0.03, 0.018, 0.038, 0.022, 0.024),
            (0.00, 1.72, -0.01, 0.00, 0.048, -0.005, 0.028),
            (-0.045, 1.70, -0.01, -0.028, 0.040, -0.005, 0.025),
            (0.045, 1.70, -0.01, 0.028, 0.040, -0.005, 0.025),
            (0.00, 1.70, -0.055, 0.00, 0.035, -0.032, 0.026),
            (-0.04, 1.68, -0.05, -0.024, 0.028, -0.028, 0.024),
            (0.04, 1.68, -0.05, 0.024, 0.028, -0.028, 0.024),
            (-0.068, 1.65, 0.01, -0.024, 0.012, 0.008, 0.022),
            (0.068, 1.65, 0.01, 0.024, 0.012, 0.008, 0.022),
        ]
        for rx, ry, rz, dx, dy, dz, w in tufts:
            p0 = np.array([rx, ry, rz], dtype=np.float32)
            p2 = p0 + np.array([dx, dy, dz], dtype=np.float32)
            p1 = p0 + np.array([dx * 0.55, dy * 0.65, dz * 0.55], dtype=np.float32)
            _add_tapered_lock(verts, uvs, indices, p0, p1, p2, w, w * 0.65, thickness=0.015)

    elif style == "curly":
        # Soft clustered curly / fluffy crown volume
        for ring_i, (ry, r_rad, n_puffs, puff_h) in enumerate([
            (1.665, 0.088, 10, 0.038),
            (1.705, 0.066, 8, 0.042),
            (1.730, 0.032, 5, 0.038),
        ]):
            for k in range(n_puffs):
                th = (k / n_puffs) * 2.0 * math.pi + ring_i * 0.35
                # Keep front bangs subtle so eyes/glasses stay clear
                if ring_i == 0 and math.cos(th) > 0.55:
                    continue
                rx = r_rad * math.sin(th)
                rz = SKULL_CENTER_Z + r_rad * math.cos(th)
                p0 = np.array([rx * 0.85, ry - 0.01, rz * 0.85], dtype=np.float32)
                out = np.array([math.sin(th) * 0.032, puff_h, math.cos(th) * 0.032], dtype=np.float32)
                p1 = p0 + out * 0.62
                p2 = p0 + out
                _add_tapered_lock(verts, uvs, indices, p0, p1, p2, 0.032, 0.026, thickness=0.020)

    elif style in ("medium", "long"):
        # Tapered layered PSX hair locks draping cleanly around sides & back (open over face)
        drop = 0.14 if style == "medium" else 0.27
        n_locks = 11
        for k in range(n_locks):
            # Sweep from right temple (-105 deg) around back (180 deg) to left temple (+105 deg)
            t = k / (n_locks - 1)
            th = math.radians(-105.0 + 210.0 * t) + math.pi  # centered on back (pi)
            sx, sz = math.sin(th), math.cos(th)
            root_r = 0.072
            p0 = np.array([sx * root_r, 1.715, SKULL_CENTER_Z + sz * root_r], dtype=np.float32)
            mid_r = 0.098 if style == "medium" else 0.106
            p1 = np.array([sx * mid_r, 1.62 - drop * 0.35, SKULL_CENTER_Z + sz * mid_r], dtype=np.float32)
            tip_r = 0.104 if style == "medium" else 0.118
            # Slight length variation per lock for natural PSX silhouette
            jitter = (0.018 if k % 2 == 0 else -0.012)
            p2 = np.array([sx * tip_r, 1.56 - drop + jitter, SKULL_CENTER_Z + sz * tip_r], dtype=np.float32)
            _add_tapered_lock(verts, uvs, indices, p0, p1, p2, 0.034, 0.028, thickness=0.016)

        # Crown cap locks so top of head blends smoothly into the side/back locks
        for k in range(6):
            th = (k / 6) * 2.0 * math.pi
            p0 = np.array([0.0, 1.732, SKULL_CENTER_Z], dtype=np.float32)
            p1 = np.array([math.sin(th) * 0.048, 1.725, SKULL_CENTER_Z + math.cos(th) * 0.048], dtype=np.float32)
            p2 = np.array([math.sin(th) * 0.088, 1.685, SKULL_CENTER_Z + math.cos(th) * 0.088], dtype=np.float32)
            _add_tapered_lock(verts, uvs, indices, p0, p1, p2, 0.028, 0.026, thickness=0.014)

    elif style == "bun":
        # Clean low-poly PSX bun / topknot at back-crown
        center = np.array([0.0, 1.69, -0.105], dtype=np.float32)
        for k in range(6):
            th = (k / 6) * 2.0 * math.pi
            p0 = center + np.array([math.sin(th) * 0.015, math.cos(th) * 0.015, 0.025], dtype=np.float32)
            p1 = center + np.array([math.sin(th) * 0.038, math.cos(th) * 0.038, -0.015], dtype=np.float32)
            p2 = center + np.array([math.sin(th) * 0.012, math.cos(th) * 0.012, -0.045], dtype=np.float32)
            _add_tapered_lock(verts, uvs, indices, p0, p1, p2, 0.024, 0.022, thickness=0.016)
    else:
        return None

    return {"positions": verts, "uvs": uvs, "indices": indices}


def estimate_hair_profile(
    front_canvas_rgba: np.ndarray | None,
    back_canvas_rgba: np.ndarray | None,
    requested_style: str = "auto",
) -> dict:
    """Use MediaPipe Hair Segmenter to classify real hair & color, and build clean tapered PSX hair mesh."""
    empty = {
        "detected": False,
        "recommended_style": "none",
        "style_label": "Base head (clean)",
        "hair_color": [48, 36, 28],
        "mesh": None,
    }
    if front_canvas_rgba is None and back_canvas_rgba is None:
        return empty

    ref = front_canvas_rgba if front_canvas_rgba is not None else back_canvas_rgba
    hair_f, hair_color = _segment_hair_on_canvas(ref)
    hair_b = None
    if back_canvas_rgba is not None:
        hair_b, back_color = _segment_hair_on_canvas(back_canvas_rgba)
        if np.count_nonzero(hair_f) < 100 and np.count_nonzero(hair_b) >= 100:
            hair_color = back_color

    px_f = int(np.count_nonzero(hair_f))
    px_b = int(np.count_nonzero(hair_b)) if hair_b is not None else 0

    recommended = "none"
    style_label = "Short / Base head"

    if px_f >= 150 or px_b >= 150:
        ys_f, xs_f = np.where(hair_f) if px_f >= 150 else np.where(hair_b)
        y_top = _canvas_y_to_world(float(np.percentile(ys_f, 1.0)))
        y_bot_back = _canvas_y_to_world(float(np.percentile(ys_f, 97.0)))
        if hair_b is not None and px_b >= 150:
            ys_b, _ = np.where(hair_b)
            y_bot_back = _canvas_y_to_world(float(np.percentile(ys_b, 97.0)))

        w_l = abs(_canvas_x_to_world(float(np.percentile(xs_f, 2.0))))
        w_r = abs(_canvas_x_to_world(float(np.percentile(xs_f, 98.0))))
        half_w = 0.5 * (w_l + w_r)

        crown_excess = y_top - SKULL_CROWN_Y
        width_excess = half_w - SKULL_HALF_W
        back_drop = max(0.0, 1.48 - y_bot_back)

        # Recommend closest modular GLB hairstyle ID based on AI-segmented hair extent
        if back_drop >= 0.14:
            recommended = "Hair_10_Long_Straight"
            style_label = "Long Straight"
        elif back_drop >= 0.08:
            recommended = "Hair_13_Bob_Cut"
            style_label = "Bob / Medium"
        elif crown_excess >= 0.042 or width_excess >= 0.042:
            recommended = "Hair_05_Curly_Afro"
            style_label = "Curly / Afro"
        elif crown_excess >= 0.024:
            recommended = "Hair_02_Messy_Spiky"
            style_label = "Messy Spiky"
        else:
            recommended = "none"
            style_label = "Short / Base head"

    chosen_style = recommended if requested_style == "auto" else requested_style

    return {
        "detected": True,
        "recommended_style": recommended,
        "active_style": chosen_style,
        "style_label": style_label,
        "hair_color": list(hair_color),
        "glb_url": f"/assets/hairstyles/{chosen_style}.glb" if chosen_style not in ("none", "auto") else None,
        "mesh": None,
    }
