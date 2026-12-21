"""Open-source MediaPipe Hair Segmenter + low-poly PSX 3D hair shell mesh generator."""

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

# Base male_casual.fbx skull ellipse reference (in world meters)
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
    # Crop head region: world Y in [1.30, 1.84], X in [-0.28, +0.28]
    px_l, py_hi = world_to_canvas(np.array([-0.28]), np.array([1.84]))
    px_r, py_lo = world_to_canvas(np.array([0.28]), np.array([1.30]))
    x0 = int(np.clip(round(float(px_l[0])), 0, CANVAS_W - 1))
    x1 = int(np.clip(round(float(px_r[0])), x0 + 16, CANVAS_W))
    y0 = int(np.clip(round(float(py_hi[0])), 0, CANVAS_H - 1))
    y1 = int(np.clip(round(float(py_lo[0])), y0 + 16, CANVAS_H))

    crop_rgba = canvas_rgba[y0:y1, x0:x1]
    alpha_f = crop_rgba[:, :, 3:4].astype(np.float32) / 255.0
    # Composite on neutral background for the hair segmenter
    crop_rgb = np.round(crop_rgba[:, :, :3].astype(np.float32) * alpha_f + 160.0 * (1.0 - alpha_f)).astype(np.uint8)

    # Resize to 256x256 (native model input) for fast, crisp segmentation
    ch, cw = crop_rgb.shape[:2]
    small_rgb = cv2.resize(crop_rgb, (256, 256), interpolation=cv2.INTER_AREA)

    seg = _get_hair_segmenter()
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)
    res = seg.segment(mp_img)
    conf_small = res.confidence_masks[1].numpy_view().copy()
    conf = cv2.resize(conf_small, (cw, ch), interpolation=cv2.INTER_LINEAR)

    # Combine AI hair probability with actual foreground person alpha
    fg_mask = crop_rgba[:, :, 3] > 90
    hair_crop_mask = (conf > 0.45) & fg_mask

    # Morphological cleanup (remove tiny speckles)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    hair_crop_mask = cv2.morphologyEx(hair_crop_mask.astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    hair_crop_mask = cv2.morphologyEx(hair_crop_mask.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0

    full_mask = np.zeros((CANVAS_H, CANVAS_W), dtype=bool)
    full_mask[y0:y1, x0:x1] = hair_crop_mask

    # Extract true median hair RGB color from AI-segmented hair pixels
    if np.count_nonzero(hair_crop_mask) >= 30:
        hair_pixels = crop_rgba[:, :, :3][hair_crop_mask]
        med = np.median(hair_pixels, axis=0)
        hair_color = (int(med[0]), int(med[1]), int(med[2]))
    else:
        hair_color = (48, 36, 28)

    return full_mask, hair_color


def _build_lowpoly_hair_mesh(
    y_top: float,
    y_bot: float,
    hairline_y: float,
    ring_rx: list[float],
    ring_y: list[float],
    back_drop: float,
) -> dict:
    """Build a clean, low-poly PSX hair cap/shell mesh (open over the face so facial features stay 100% untouched)."""
    # Angular sweep around the head: from right temple (-115 deg) around the back (180 deg) to left temple (+115 deg)
    # Plus full 360° closed crown above the hairline!
    n_seg = 12
    n_rings = len(ring_y)

    verts: list[float] = []
    uvs: list[float] = []
    indices: list[int] = []

    # Generate rings from bottom to top, plus a single crown apex vertex
    for ri in range(n_rings):
        y = ring_y[ri]
        rx_outer = ring_rx[ri]
        # Depth (Z radius) scales smoothly with width
        rz_outer = max(0.088, rx_outer * 1.04)

        # How much this ring is above the forehead bangs/hairline (0 = below forehead, 1 = above forehead)
        above_face = float(np.clip((y - hairline_y) / 0.045, 0.0, 1.0))

        for si in range(n_seg):
            # Angle 0 = +Z (front center), +pi/2 = +X (left), pi = -Z (back), -pi/2 = -X (right)
            theta = (si / n_seg) * 2.0 * math.pi
            sin_t = math.sin(theta)
            cos_t = math.cos(theta)

            # Face opening: on front-facing vertices below hairline_y, tuck cleanly inward inside skull
            # so hair shell NEVER clips over eyes, glasses, nose, or mouth!
            front_fac = max(0.0, cos_t)  # 1 at front center, 0 at sides/back
            tuck = (1.0 - above_face) * (front_fac ** 1.4)

            rx = rx_outer * (1.0 - 0.34 * tuck)
            rz = rz_outer * (1.0 - 0.42 * tuck)

            # Back hair drops slightly lower than front hairline for long hair
            y_drop = 0.0
            if ri <= 2 and cos_t < 0.0 and back_drop > 0.01:
                y_drop = -back_drop * (-cos_t) * (1.0 - ri / 3.0)

            vx = rx * sin_t
            vz = SKULL_CENTER_Z + rz * cos_t
            vy = y + y_drop

            verts.extend([round(vx, 5), round(vy, 5), round(vz, 5)])
            uvs.extend([round(si / n_seg, 4), round(ri / max(1, n_rings), 4)])

    # Crown apex vertex
    apex_idx = n_rings * n_seg
    verts.extend([0.0, round(y_top + 0.006, 5), round(SKULL_CENTER_Z - 0.005, 5)])
    uvs.extend([0.5, 1.0])

    # Build quad strips between rings, skipping front-center face-opening triangles below hairline
    for ri in range(n_rings - 1):
        y_mid = 0.5 * (ring_y[ri] + ring_y[ri + 1])
        is_face_zone = y_mid < (hairline_y + 0.015)
        for si in range(n_seg):
            si_next = (si + 1) % n_seg
            theta_mid = ((si + 0.5) / n_seg) * 2.0 * math.pi
            # Leave clean open window over the face below the hairline!
            if is_face_zone and math.cos(theta_mid) > 0.38:
                continue

            a = ri * n_seg + si
            b = ri * n_seg + si_next
            c = (ri + 1) * n_seg + si
            d = (ri + 1) * n_seg + si_next
            indices.extend([a, b, d, a, d, c])

    # Cap the crown with a clean low-poly triangle fan
    top_ring_start = (n_rings - 1) * n_seg
    for si in range(n_seg):
        si_next = (si + 1) % n_seg
        indices.extend([top_ring_start + si, top_ring_start + si_next, apex_idx])

    return {
        "positions": verts,
        "uvs": uvs,
        "indices": indices,
    }


def estimate_hair_profile(
    front_canvas_rgba: np.ndarray | None,
    back_canvas_rgba: np.ndarray | None,
) -> dict:
    """Use MediaPipe Hair Segmenter to isolate real hair pixels and build an accurate low-poly PSX hair mesh."""
    empty = {
        "detected": False,
        "needs_mesh": False,
        "style_label": "Default head",
        "hair_color": [48, 36, 28],
        "crown_dy": 0.0,
        "width_scale": 1.0,
        "back_length": 0.0,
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

    px_count_f = int(np.count_nonzero(hair_f))
    px_count_b = int(np.count_nonzero(hair_b)) if hair_b is not None else 0

    if px_count_f < 150 and px_count_b < 150:
        return {**empty, "detected": True, "style_label": "Very short / buzz"}

    # Analyze vertical & horizontal extent of ONLY the AI-segmented hair pixels
    ys_f, xs_f = np.where(hair_f) if px_count_f >= 150 else np.where(hair_b)
    y_top = _canvas_y_to_world(float(np.percentile(ys_f, 1.0)))
    y_bot_front = _canvas_y_to_world(float(np.percentile(ys_f, 97.0)))

    # Estimate forehead hairline Y (bottom of hair in the center X strip [-0.04, +0.04])
    px_cl, _ = world_to_canvas(np.array([-0.04]), np.array([1.65]))
    px_cr, _ = world_to_canvas(np.array([0.04]), np.array([1.65]))
    c_strip = hair_f[:, int(px_cl[0]) : int(px_cr[0])]
    if np.any(c_strip):
        c_ys = np.where(c_strip)[0]
        hairline_y = float(np.clip(_canvas_y_to_world(float(np.percentile(c_ys, 94.0))), 1.615, 1.695))
    else:
        hairline_y = 1.645

    # Back hair drop length (how far down actual AI-segmented hair extends on the back photo)
    y_bot_back = y_bot_front
    if hair_b is not None and px_count_b >= 150:
        ys_b, _ = np.where(hair_b)
        y_bot_back = _canvas_y_to_world(float(np.percentile(ys_b, 97.0)))

    # Clamp sensible world bounds
    y_top = float(np.clip(y_top, 1.69, 1.83))
    y_bot = float(np.clip(min(y_bot_front, 1.56), 1.38, 1.56))
    back_drop = float(np.clip(1.48 - y_bot_back, 0.0, 0.22))

    # Measure real hair width across 6 smooth rings from y_bot to y_top
    n_rings = 6
    ring_y = np.linspace(y_bot, y_top - 0.008, n_rings).tolist()
    ring_rx = []
    max_excess_w = 0.0

    for ry in ring_y:
        _, py = world_to_canvas(np.array([0.0]), np.array([ry]))
        iy = int(np.clip(round(float(py[0])), 0, CANVAS_H - 1))
        # Check band ±3px for stability
        band = hair_f[max(0, iy - 3) : min(CANVAS_H, iy + 4), :]
        if hair_b is not None:
            band_b = hair_b[max(0, iy - 3) : min(CANVAS_H, iy + 4), :]
            band = band | band_b

        # Base skull radius at height ry (ellipsoid)
        t_skull = np.clip((ry - SKULL_CENTER_Y) / (SKULL_CROWN_Y - SKULL_CENTER_Y), -1.0, 1.0)
        base_r = SKULL_HALF_W * math.sqrt(max(0.12, 1.0 - 0.85 * t_skull * t_skull))

        if np.any(band):
            b_xs = np.where(band)[1]
            w_l = abs(_canvas_x_to_world(float(np.percentile(b_xs, 2.0))))
            w_r = abs(_canvas_x_to_world(float(np.percentile(b_xs, 98.0))))
            hw = 0.5 * (w_l + w_r)
            hw = float(np.clip(hw, base_r + 0.004, 0.165))
            max_excess_w = max(max_excess_w, hw - base_r)
        else:
            hw = base_r + 0.004
        ring_rx.append(round(hw, 4))

    # Smooth ring widths vertically so the PSX hair silhouette is clean, never jagged
    if len(ring_rx) >= 3:
        smoothed = ring_rx[:]
        for i in range(1, len(ring_rx) - 1):
            smoothed[i] = round(0.25 * ring_rx[i - 1] + 0.50 * ring_rx[i] + 0.25 * ring_rx[i + 1], 4)
        ring_rx = smoothed

    crown_excess = max(0.0, y_top - SKULL_CROWN_Y)
    width_scale = float(np.clip((SKULL_HALF_W + max_excess_w) / SKULL_HALF_W, 1.0, 1.55))
    back_length = float(np.clip(back_drop / 0.18, 0.0, 1.0))

    # Only spawn the 3D hair shell when the user's real hair actually adds volume/height/length beyond the base head
    needs_mesh = (crown_excess >= 0.014) or (max_excess_w >= 0.016) or (back_drop >= 0.03)

    if back_drop >= 0.08:
        style_label = "Long hair"
    elif crown_excess >= 0.035 or max_excess_w >= 0.035:
        style_label = "Full / curly volume"
    elif needs_mesh:
        style_label = "Medium hair"
    else:
        style_label = "Short / close-cropped"

    mesh = _build_lowpoly_hair_mesh(
        y_top=y_top,
        y_bot=y_bot,
        hairline_y=hairline_y,
        ring_rx=ring_rx,
        ring_y=[round(y, 4) for y in ring_y],
        back_drop=back_drop,
    )

    return {
        "detected": True,
        "needs_mesh": needs_mesh,
        "style_label": style_label,
        "hair_color": list(hair_color),
        "crown_dy": round(crown_excess, 4),
        "width_scale": round(width_scale, 3),
        "back_length": round(back_length, 3),
        "mesh": mesh,
    }
