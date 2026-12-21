"""3D-to-UV photo baking and authentic PSX-era texture stylization."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .fbx_mesh import CANVAS_H, CANVAS_W, UV_SIZE, RigMeshData, world_to_canvas


# Authentic Sony PlayStation GPU 4x4 Bayer ordered dithering matrix (normalized -0.5..+0.5)
BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
    - 0.5
)


@dataclass
class PSXStyleParams:
    tex_res: int = 128            # 64, 128, or 256 (PSX native texture resolution)
    color_bits: int = 5           # 5 = authentic PS1 RGB555 (32 levels/channel)
    dither_strength: float = 1.0  # 0.0..1.5 Bayer 4x4 ordered dithering
    palette_colors: int = 0       # 0 = off (RGB555), or 16/32/64/128/256 CLUT
    contrast: float = 1.12        # Slight retro contrast punch
    saturation: float = 1.08      # Slight retro color pop
    sharpen: float = 0.65         # Keep facial details crisp before downscale
    seam_blend: float = 0.25      # Front/back blend zone width on surface normal Z


def _voronoi_fill_foreground(rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fill transparent background pixels with the nearest opaque foreground pixel color.

    This guarantees that if a person's arms or head slightly miss the 3D rig silhouette,
    projection pulls clean skin/clothing color instead of black or room background.
    """
    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3]
    fg_mask = alpha > 80

    if not np.any(fg_mask):
        return rgb, np.ones((rgba.shape[0], rgba.shape[1]), dtype=np.float32)

    if np.all(fg_mask):
        return rgb, np.ones((rgba.shape[0], rgba.shape[1]), dtype=np.float32)

    # Distance transform with labels returns nearest foreground pixel index for every pixel
    inv_mask = (~fg_mask).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(
        inv_mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )

    # Map each label (1-based) to its foreground (y, x) coordinate
    fg_ys, fg_xs = np.where(fg_mask)
    filled = rgb.copy()
    bg_ys, bg_xs = np.where(~fg_mask)
    nearest_idx = labels[bg_ys, bg_xs] - 1
    nearest_idx = np.clip(nearest_idx, 0, len(fg_ys) - 1)
    filled[bg_ys, bg_xs] = rgb[fg_ys[nearest_idx], fg_xs[nearest_idx]]

    # Softly blur only the extrapolated region so stretched edges look smooth, not streaky
    blurred = cv2.GaussianBlur(filled, (9, 9), 3.0)
    blend = np.clip(dist / 12.0, 0.0, 1.0)[:, :, None]
    filled = np.round(filled * (1.0 - blend) + blurred * blend).astype(np.uint8)

    # Confidence map: 1 inside foreground, decaying outside
    conf = np.exp(-dist / 18.0).astype(np.float32)
    return filled, conf


def _bilinear_sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fast bilinear sampling of (H, W, C) or (H, W) array at float coordinates (x, y)."""
    h, w = img.shape[:2]
    x = np.clip(x, 0.0, w - 1.001)
    y = np.clip(y, 0.0, h - 1.001)

    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = (x - x0).astype(np.float32)
    wy = (y - y0).astype(np.float32)
    if img.ndim == 3:
        wx = wx[:, None]
        wy = wy[:, None]

    c00 = img[y0, x0].astype(np.float32)
    c10 = img[y0, x1].astype(np.float32)
    c01 = img[y1, x0].astype(np.float32)
    c11 = img[y1, x1].astype(np.float32)

    top = c00 * (1.0 - wx) + c10 * wx
    bot = c01 * (1.0 - wx) + c11 * wx
    return top * (1.0 - wy) + bot * wy


def _dilate_uv_islands(rgb: np.ndarray, mask: np.ndarray, iterations: int = 8) -> np.ndarray:
    """Bleed UV island colors outward into unused UV background pixels to prevent dark seams."""
    out = rgb.copy()
    cur_mask = mask.copy()
    for _ in range(iterations):
        dilated = cv2.dilate(cur_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ring = dilated & (~cur_mask)
        if not np.any(ring):
            break
        # Average valid neighbors
        masked_rgb = out.astype(np.float32) * cur_mask[:, :, None]
        sum_rgb = cv2.boxFilter(masked_rgb, -1, (3, 3), normalize=False)
        cnt = cv2.boxFilter(cur_mask.astype(np.float32), -1, (3, 3), normalize=False)
        valid = ring & (cnt > 0.5)
        out[valid] = np.clip(np.round(sum_rgb[valid] / cnt[valid, None]), 0, 255).astype(np.uint8)
        cur_mask = cur_mask | valid
    return out


def _apply_psx_style(rgb: np.ndarray, style: PSXStyleParams) -> np.ndarray:
    """Apply authentic PlayStation 1 era texture processing: sharpen, tone, downscale, Bayer RGB555 dither."""
    img = rgb.astype(np.float32)

    # 1. Pre-downscale sharpening so facial features survive 128x128 or 64x64
    if style.sharpen > 0.01:
        blurred = cv2.GaussianBlur(img, (0, 0), 1.0)
        img = img + style.sharpen * (img - blurred)

    # 2. Contrast & Saturation
    if abs(style.contrast - 1.0) > 0.01:
        img = (img - 127.5) * style.contrast + 127.5
    if abs(style.saturation - 1.0) > 0.01:
        luma = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2])[:, :, None]
        img = luma + (img - luma) * style.saturation

    img = np.clip(img, 0, 255).astype(np.uint8)

    # 3. Downscale to authentic PSX texture resolution (64 / 128 / 256)
    res = int(np.clip(style.tex_res, 32, UV_SIZE))
    if res < UV_SIZE:
        small = cv2.resize(img, (res, res), interpolation=cv2.INTER_AREA)
    else:
        small = img.copy()

    # 4. Bayer 4x4 ordered dithering + N-bit color depth quantization (default 5-bit = PS1 RGB555)
    bits = int(np.clip(style.color_bits, 2, 8))
    levels = (1 << bits) - 1
    step = 255.0 / levels

    h, w = small.shape[:2]
    bayer_tiled = np.tile(BAYER_4X4, ((h + 3) // 4, (w + 3) // 4))[:h, :w, None]

    f_img = small.astype(np.float32)
    if style.dither_strength > 0.001 and bits < 8:
        f_img = f_img + bayer_tiled * step * style.dither_strength

    quant = np.round(np.clip(f_img, 0.0, 255.0) / step) * step
    quant_u8 = np.clip(np.round(quant), 0, 255).astype(np.uint8)

    # 5. Optional PS1 CLUT palette quantization (16 / 32 / 64 / 128 / 256 colors)
    if style.palette_colors and style.palette_colors >= 4:
        pil_q = Image.fromarray(quant_u8, mode="RGB").quantize(
            colors=int(np.clip(style.palette_colors, 4, 256)),
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.NONE,
        )
        quant_u8 = np.asarray(pil_q.convert("RGB"), dtype=np.uint8)

    # 6. Upscale back to 256x256 with NEAREST so texels stay razor-sharp for male_casual.fbx
    if res < UV_SIZE:
        out = cv2.resize(quant_u8, (UV_SIZE, UV_SIZE), interpolation=cv2.INTER_NEAREST)
    else:
        out = quant_u8

    return out


def bake_psx_texture(
    rig: RigMeshData,
    front_canvas_rgba: np.ndarray | None,
    back_canvas_rgba: np.ndarray | None,
    style: PSXStyleParams,
) -> np.ndarray:
    """Bake aligned front & back photos onto the rig's 256x256 UV map with PSX styling."""
    if front_canvas_rgba is None and back_canvas_rgba is None:
        raise ValueError("At least one photo (front or back) is required to bake a texture.")

    # If only one side is provided, mirror it as a fallback for the opposite side
    if front_canvas_rgba is None:
        front_canvas_rgba = cv2.flip(back_canvas_rgba, 1)
    if back_canvas_rgba is None:
        back_canvas_rgba = cv2.flip(front_canvas_rgba, 1)

    front_rgb, front_conf = _voronoi_fill_foreground(front_canvas_rgba)
    back_rgb, back_conf = _voronoi_fill_foreground(back_canvas_rgba)

    mask = rig.uv_mask
    pos = rig.pos_map[mask]      # (N, 3)
    norm = rig.norm_map[mask]    # (N, 3)

    # Project 3D vertex positions onto Front (+Z) and Back (-Z) orthographic canvases
    fx, fy = world_to_canvas(pos[:, 0], pos[:, 1], is_back=False)
    bx, by = world_to_canvas(pos[:, 0], pos[:, 1], is_back=True)

    c_front = _bilinear_sample(front_rgb, fx, fy)
    c_back = _bilinear_sample(back_rgb, bx, by)
    w_front_conf = _bilinear_sample(front_conf, fx, fy)
    w_back_conf = _bilinear_sample(back_conf, bx, by)

    # Smoothstep front/back blending based on surface normal Z
    nz = norm[:, 2]
    blend_w = max(0.02, float(style.seam_blend))
    t = np.clip((nz + blend_w) / (2.0 * blend_w), 0.0, 1.0)
    w_front = t * t * (3.0 - 2.0 * t)
    w_back = 1.0 - w_front

    # Bias slightly toward whichever side actually had real foreground pixels at the side seam
    side_zone = (nz > -blend_w) & (nz < blend_w)
    if np.any(side_zone):
        wf = w_front[side_zone] * (0.25 + 0.75 * w_front_conf[side_zone])
        wb = w_back[side_zone] * (0.25 + 0.75 * w_back_conf[side_zone])
        denom = np.maximum(wf + wb, 1e-5)
        w_front[side_zone] = wf / denom
        w_back[side_zone] = wb / denom

    blended = c_front * w_front[:, None] + c_back * w_back[:, None]

    raw_tex = np.zeros((UV_SIZE, UV_SIZE, 3), dtype=np.uint8)
    raw_tex[mask] = np.clip(np.round(blended), 0, 255).astype(np.uint8)

    # Dilate UV islands to eliminate dark mip/edge seams
    padded = _dilate_uv_islands(raw_tex, mask, iterations=10)

    # Apply PSX era graphic style
    psx_rgb = _apply_psx_style(padded, style)

    # Return RGBA (256x256) matching original man_tex.png format
    psx_rgba = np.dstack([psx_rgb, np.full((UV_SIZE, UV_SIZE), 255, dtype=np.uint8)])
    return psx_rgba
