"""Photo preprocessing: background removal (rembg) and automatic rig alignment."""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

from .fbx_mesh import CANVAS_H, CANVAS_W

_REMBG_SESSION = None


@dataclass
class AlignParams:
    scale: float = 1.0
    offset_x: float = 0.0   # Normalized canvas units (-1..1)
    offset_y: float = 0.0   # Normalized canvas units (-1..1)
    stretch_x: float = 1.0  # Horizontal width adjustment (0.6..1.5)
    flip_x: bool = False


def _get_rembg_session():
    global _REMBG_SESSION
    if _REMBG_SESSION is None:
        from rembg import new_session
        _REMBG_SESSION = new_session("u2netp")
    return _REMBG_SESSION


def load_and_segment_photo(image_bytes: bytes, remove_bg: bool = True) -> np.ndarray:
    """Load an image, apply EXIF orientation, resize to a sensible working size, and optionally remove background."""
    pil_img = Image.open(io.BytesIO(image_bytes))
    pil_img = ImageOps.exif_transpose(pil_img)

    # Cap resolution for fast processing while preserving crisp detail
    max_dim = 1024
    if max(pil_img.size) > max_dim:
        pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    has_meaningful_alpha = False
    if pil_img.mode == "RGBA":
        alpha = np.asarray(pil_img.getchannel("A"))
        if np.any(alpha < 245) and np.any(alpha > 10):
            has_meaningful_alpha = True

    if remove_bg and not has_meaningful_alpha:
        try:
            from rembg import remove
            session = _get_rembg_session()
            pil_rgb = pil_img.convert("RGB")
            out_img = remove(pil_rgb, session=session)
            rgba = np.asarray(out_img.convert("RGBA"), dtype=np.uint8)
        except Exception:
            # Graceful fallback if rembg model download fails offline
            rgba = np.asarray(pil_img.convert("RGBA"), dtype=np.uint8)
    else:
        rgba = np.asarray(pil_img.convert("RGBA"), dtype=np.uint8)

    return rgba


def compute_auto_align(rgba: np.ndarray, rig_bounds: dict) -> AlignParams:
    """Compute default alignment placing the person's head-to-toe silhouette inside the rig bounds."""
    h, w = rgba.shape[:2]
    alpha = rgba[:, :, 3]
    fg = alpha > 40

    if np.count_nonzero(fg) < (h * w * 0.01):
        # Fallback: full image
        y0, y1 = 0, h - 1
        x0, x1 = 0, w - 1
    else:
        ys, xs = np.where(fg)
        # Use 0.5th and 99.5th percentiles to ignore stray single-pixel noise
        y0 = int(np.percentile(ys, 0.5))
        y1 = int(np.percentile(ys, 99.5))
        x0 = int(np.percentile(xs, 1.0))
        x1 = int(np.percentile(xs, 99.0))

    person_h = max(1, y1 - y0)
    person_w = max(1, x1 - x0)
    person_cx = (x0 + x1) * 0.5
    person_cy = (y0 + y1) * 0.5

    # Target rig height & center in canvas pixels
    target_y_top = rig_bounds["y_top"] * CANVAS_H
    target_y_bot = rig_bounds["y_bot"] * CANVAS_H
    target_h = target_y_bot - target_y_top
    target_cy = (target_y_top + target_y_bot) * 0.5
    target_cx = CANVAS_W * 0.5

    # Base scale maps image height -> CANVAS_H; align.scale multiplies that
    base_scale = CANVAS_H / float(h)
    needed_px_scale = target_h / float(person_h)
    scale = needed_px_scale / base_scale

    # Compute offset so person's bounding center lands on rig center
    dx_px = target_cx - (person_cx - w * 0.5) * (base_scale * scale) - CANVAS_W * 0.5
    dy_px = target_cy - (person_cy - h * 0.5) * (base_scale * scale) - CANVAS_H * 0.5

    # Gentle horizontal width fit if the person is much wider/narrower than the rig
    rig_w_px = (rig_bounds["x_max"] - rig_bounds["x_min"]) * CANVAS_W
    scaled_w_px = person_w * (base_scale * scale)
    stretch_x = 1.0
    if scaled_w_px > 10:
        ratio = rig_w_px / scaled_w_px
        # Keep proportions natural: clamp gentle auto-fit
        stretch_x = float(np.clip(ratio, 0.85, 1.18))

    return AlignParams(
        scale=float(np.clip(scale, 0.25, 4.0)),
        offset_x=float(np.clip(dx_px / CANVAS_W, -0.8, 0.8)),
        offset_y=float(np.clip(dy_px / CANVAS_H, -0.8, 0.8)),
        stretch_x=round(stretch_x, 3),
        flip_x=False,
    )


def render_aligned_canvas(rgba: np.ndarray, align: AlignParams) -> np.ndarray:
    """Warp the segmented RGBA photo onto the (CANVAS_H, CANVAS_W) rig projection canvas."""
    src = cv2.flip(rgba, 1) if align.flip_x else rgba
    h, w = src.shape[:2]

    base_scale = CANVAS_H / float(h)
    sx = base_scale * align.scale * align.stretch_x
    sy = base_scale * align.scale

    cx_dst = CANVAS_W * (0.5 + align.offset_x)
    cy_dst = CANVAS_H * (0.5 + align.offset_y)

    tx = cx_dst - (w * 0.5) * sx
    ty = cy_dst - (h * 0.5) * sy

    mat = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float32)
    warped = cv2.warpAffine(
        src,
        mat,
        (CANVAS_W, CANVAS_H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return warped
