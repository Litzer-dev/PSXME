"""3D-to-UV photo baking, limb-edge cleanup, shadow recovery, face detail boost, and PSX stylization."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from . import texture_ai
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
    face_restore: float = 0.0
    ai_repair: bool = False
    tex_res: int = 128            # 64, 128, or 256 (PSX native texture resolution)
    color_bits: int = 5           # 5 = authentic PS1 RGB555 (32 levels/channel)
    dither_strength: float = 1.0  # 0.0..1.5 Bayer 4x4 ordered dithering
    palette_colors: int = 0       # 0 = off (RGB555), or 16/32/64/128/256 CLUT
    contrast: float = 1.10        # Slight retro contrast punch
    saturation: float = 1.08      # Slight retro color pop
    sharpen: float = 0.70         # Keep facial details crisp before downscale
    seam_blend: float = 0.25      # Front/back blend zone width on surface normal Z
    shadow_lift: float = 0.38     # Lift dark room shadows on legs / under-chin (0..1)
    edge_inset: int = 6           # Erode silhouette N px before extrapolating limbs (eliminates dark strips)
    face_boost: float = 0.65      # Preserve higher clarity & crispness on the face UV island (0..1)
    denoise: float = 0.40         # Clean webcam grain on body skin while keeping edges sharp (0..1)


def _repair_small_gaps(rgba: np.ndarray, repair_fn=None) -> np.ndarray:
    """Repair enclosed cutout pinholes without bridging open gaps between limbs."""
    missing = (rgba[:, :, 3] <= 90).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(missing, connectivity=8)
    height, width = missing.shape
    repair = np.zeros(count, dtype=np.uint8)
    large = np.zeros_like(repair)
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if (area <= 160 and max(w, h) <= 20 and x >= 4 and y >= 4
                and x + w <= width - 4 and y + h <= height - 4):
            repair[index] = 255
        elif (repair_fn and area <= 18000 and max(w, h) <= 200
              and x >= 4 and y >= 4 and x + w <= width - 4 and y + h <= height - 4):
            large[index] = 255
    if large.any():
        holes = large[labels]
        rgba = rgba.copy()
        rgba[:, :, :3] = repair_fn(rgba[:, :, :3], holes)
        rgba[holes > 0, 3] = 255
    if not repair.any():
        return rgba
    mask = repair[labels]
    out = rgba.copy()
    out[:, :, :3] = cv2.inpaint(rgba[:, :, :3], mask, 3, cv2.INPAINT_TELEA)
    out[mask > 0, 3] = 255
    return out


def _local_light(luma: np.ndarray, foreground: np.ndarray) -> np.ndarray:
    """Estimate broad illumination from subject pixels only, at quarter scale."""
    h, w = luma.shape
    small = (max(1, w // 4), max(1, h // 4))
    weight = foreground.astype(np.float32)
    pair = np.dstack((luma * weight, weight))
    reduced = cv2.resize(pair, small, interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(reduced, (0, 0), 8.75)
    light = blurred[:, :, 0] / np.maximum(blurred[:, :, 1], 1e-6)
    return cv2.resize(light, (w, h), interpolation=cv2.INTER_LINEAR)


def _lift_shadows_and_denoise(rgb: np.ndarray, shadow_lift: float, denoise: float, foreground: np.ndarray) -> np.ndarray:
    """Even out harsh overhead room shadows (legs/under-chin) and reduce webcam sensor grain."""
    out = rgb.copy()

    # 1. Edge-preserving bilateral denoise to clean blotchy webcam noise on chest & legs
    if denoise > 0.02:
        d = 5 if denoise < 0.6 else 7
        sigma = 18.0 + 42.0 * float(np.clip(denoise, 0.0, 1.0))
        filtered = cv2.bilateralFilter(out, d, sigma, sigma * 0.6)
        # Preserve high contrast details such as eyelids, glasses and shirt lettering.
        gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
        edges = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        protect = np.clip((edges.astype(np.float32) - 20) / 55, 0, 1)[:, :, None]
        out = np.rint(filtered + (out.astype(np.float32) - filtered) * protect).astype(np.uint8)

    # 2. Gentle shadow recovery in LAB luminance (brightens dark legs/chin without washing out highlights)
    if shadow_lift > 0.02:
        strength = float(np.clip(shadow_lift, 0.0, 1.0))
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB).astype(np.float32)
        L = lab[:, :, 0] / 255.0

        # Smooth gamma/curve lift targeting shadows (low L) while keeping highlights anchored
        # Also apply subtle local illumination equalization so lower legs match upper torso exposure
        blur_L = _local_light(L, foreground)
        local_gain = np.clip(0.52 / np.maximum(blur_L, 0.16), 0.88, 1.55)
        L_even = np.clip(L * (1.0 + (local_gain - 1.0) * strength * 0.55), 0.0, 1.0)

        # Classic shadow lift curve: lifts darks, preserves midtones & highlights
        shadow_weight = (1.0 - L_even) ** 2.2
        L_lifted = np.clip(L_even + shadow_weight * (0.28 * strength), 0.0, 1.0)

        lab[:, :, 0] = L_lifted * 255.0
        out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

    return out


def _voronoi_fill_foreground(
    rgba: np.ndarray,
    edge_inset: int = 6,
    shadow_lift: float = 0.38,
    denoise: float = 0.40,
) -> tuple[np.ndarray, np.ndarray]:
    """Erode silhouette edges before Voronoi fill so extrapolated leg/arm sides pull clean interior skin/cloth."""
    raw_fg = rgba[:, :, 3] > 90
    rgb = _lift_shadows_and_denoise(rgba[:, :, :3], shadow_lift, denoise, raw_fg)

    if not np.any(raw_fg):
        return rgb, np.ones((rgba.shape[0], rgba.shape[1]), dtype=np.float32)

    if np.all(raw_fg):
        return rgb, np.ones((rgba.shape[0], rgba.shape[1]), dtype=np.float32)

    # Erode silhouette inward by edge_inset pixels so dark silhouette fringe/shadow pixels are NEVER extrapolated
    # onto wider parts of the rig (like outer shins, ankles, or shoulders).
    # Use a gentler 2px inset in the upper head/neck zone (top 28% of canvas) so narrow necks, ears, and
    # jawlines keep their real skin pixels instead of extrapolating dark hair or shirt collars.
    inset = max(0, int(edge_inset))
    if inset > 0:
        k_size = inset * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        eroded_fg = cv2.erode(raw_fg.astype(np.uint8), kernel) > 0
        thin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mild_fg = cv2.erode(raw_fg.astype(np.uint8), thin_kernel) > 0
        core_fg = eroded_fg if np.count_nonzero(eroded_fg) > (np.count_nonzero(raw_fg) * 0.45) else mild_fg
        head_cut_y = int(round(rgba.shape[0] * 0.28))
        core_fg[:head_cut_y, :] = mild_fg[:head_cut_y, :]
    else:
        core_fg = raw_fg

    if not np.any(core_fg):
        core_fg = raw_fg

    # Distance transform from clean interior core -> nearest interior pixel for every outer/background pixel
    inv_core = (~core_fg).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(
        inv_core, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )

    fg_ys, fg_xs = np.where(core_fg)
    filled = rgb.copy()
    bg_ys, bg_xs = np.where(~core_fg)
    nearest_idx = np.clip(labels[bg_ys, bg_xs] - 1, 0, len(fg_ys) - 1)
    filled[bg_ys, bg_xs] = rgb[fg_ys[nearest_idx], fg_xs[nearest_idx]]

    # Smoothly soften the extrapolated zone so wide leg/arm wrap-around looks natural
    blurred = cv2.GaussianBlur(filled, (15, 15), 5.0)
    blend = np.clip(dist / 22.0, 0.0, 1.0)[:, :, None]
    filled = np.round(filled * (1.0 - blend) + blurred * blend).astype(np.uint8)

    # Confidence map based on distance from the clean interior core
    conf = np.exp(-dist / 36.0).astype(np.float32)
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


def _dilate_uv_islands(rgb: np.ndarray, mask: np.ndarray, iterations: int = 10) -> np.ndarray:
    """Bleed UV island colors outward into unused UV background pixels to prevent dark seams."""
    out = rgb.copy()
    cur_mask = mask.copy()
    for _ in range(iterations):
        dilated = cv2.dilate(cur_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ring = dilated & (~cur_mask)
        if not np.any(ring):
            break
        masked_rgb = out.astype(np.float32) * cur_mask[:, :, None]
        sum_rgb = cv2.boxFilter(masked_rgb, -1, (3, 3), normalize=False)
        cnt = cv2.boxFilter(cur_mask.astype(np.float32), -1, (3, 3), normalize=False)
        valid = ring & (cnt > 0.5)
        out[valid] = np.clip(np.round(sum_rgb[valid] / cnt[valid, None]), 0, 255).astype(np.uint8)
        cur_mask = cur_mask | valid
    return out


def _quantize_psx_rgb(img_u8: np.ndarray, style: PSXStyleParams) -> np.ndarray:
    """Apply Bayer 4x4 ordered dithering + RGB555 quantization + optional CLUT palette."""
    bits = int(np.clip(style.color_bits, 2, 8))
    levels = (1 << bits) - 1
    step = 255.0 / levels

    h, w = img_u8.shape[:2]
    bayer_tiled = np.tile(BAYER_4X4, ((h + 3) // 4, (w + 3) // 4))[:h, :w, None]

    f_img = img_u8.astype(np.float32)
    if style.dither_strength > 0.001 and bits < 8:
        # Taper dithering in deep blacks (<28 luma) so black shirts/pants don't get greenish checker noise
        luma = 0.299 * f_img[:, :, 0] + 0.587 * f_img[:, :, 1] + 0.114 * f_img[:, :, 2]
        dark_fade = np.clip((luma - 10.0) / 22.0, 0.0, 1.0)[:, :, None]
        f_img = f_img + bayer_tiled * step * style.dither_strength * dark_fade

    quant = np.round(np.clip(f_img, 0.0, 255.0) / step) * step
    quant_u8 = np.clip(np.round(quant), 0, 255).astype(np.uint8)

    if style.palette_colors and style.palette_colors >= 4:
        pil_q = Image.fromarray(quant_u8, mode="RGB").quantize(
            colors=int(np.clip(style.palette_colors, 4, 256)),
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.NONE,
        )
        quant_u8 = np.asarray(pil_q.convert("RGB"), dtype=np.uint8)

    return quant_u8


def _apply_psx_style(rgb: np.ndarray, face_mask: np.ndarray, style: PSXStyleParams) -> np.ndarray:
    """Apply authentic PSX texture processing with face-priority sharpness & detail preservation."""
    img = rgb.astype(np.float32)

    # 1. Pre-downscale sharpening (extra local crispness on face features: eyes, glasses, mouth)
    if style.sharpen > 0.01 or style.face_boost > 0.01:
        blurred = cv2.GaussianBlur(img, (0, 0), 1.0)
        detail = img - blurred
        sharp_map = np.full((UV_SIZE, UV_SIZE, 1), style.sharpen, dtype=np.float32)
        if style.face_boost > 0.01:
            face_soft = cv2.GaussianBlur(face_mask.astype(np.float32), (7, 7), 2.0)[:, :, None]
            sharp_map = sharp_map + face_soft * (style.face_boost * 0.95)
        # Limit halos around high-contrast face features and clothing boundaries.
        kernel = np.ones((3, 3), np.uint8)
        img = np.clip(img + sharp_map * detail, cv2.erode(img, kernel), cv2.dilate(img, kernel))

    # 2. Contrast & Saturation
    if abs(style.contrast - 1.0) > 0.01:
        img = (img - 127.5) * style.contrast + 127.5
    if abs(style.saturation - 1.0) > 0.01:
        luma = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2])[:, :, None]
        img = luma + (img - luma) * style.saturation

    img_u8 = np.clip(img, 0, 255).astype(np.uint8)

    # 3. Downscale body to target PSX resolution (64 / 128 / 256) and quantize
    res = int(np.clip(style.tex_res, 32, UV_SIZE))
    if res < UV_SIZE:
        small = cv2.resize(img_u8, (res, res), interpolation=cv2.INTER_AREA)
        body_q = cv2.resize(_quantize_psx_rgb(small, style), (UV_SIZE, UV_SIZE), interpolation=cv2.INTER_NEAREST)
    else:
        body_q = _quantize_psx_rgb(img_u8, style)

    # 4. Face-priority detail preservation: when face_boost > 0 and tex_res < 256, keep the face UV island
    #    at 1 tier higher PSX resolution (still RGB555 Bayer-dithered!) so eyes/glasses/mouth stay readable!
    if style.face_boost > 0.05 and res < UV_SIZE and np.any(face_mask):
        face_res = min(UV_SIZE, res * 2)
        if face_res < UV_SIZE:
            f_small = cv2.resize(img_u8, (face_res, face_res), interpolation=cv2.INTER_AREA)
            face_q = cv2.resize(_quantize_psx_rgb(f_small, style), (UV_SIZE, UV_SIZE), interpolation=cv2.INTER_NEAREST)
        else:
            face_q = _quantize_psx_rgb(img_u8, style)

        # Use crisp higher-tier PSX pixels cleanly over the dedicated head/face UV island
        # (no ghostly alpha-blend with the coarser body downscale!)
        f_mask = cv2.dilate(face_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        body_q[f_mask] = face_q[f_mask]

    return body_q


def _reinhard_lab_match(src_rgb_pts: np.ndarray, dst_rgb_pts: np.ndarray) -> np.ndarray:
    """Color-match src RGB samples (N, 3) to dst RGB samples (N, 3) in LAB space."""
    dst_u8 = np.clip(dst_rgb_pts, 0, 255).astype(np.uint8).reshape(1, -1, 3)
    src_u8 = np.clip(src_rgb_pts, 0, 255).astype(np.uint8).reshape(1, -1, 3)
    dst_lab = cv2.cvtColor(dst_u8, cv2.COLOR_RGB2LAB).astype(np.float32)[0]
    src_lab = cv2.cvtColor(src_u8, cv2.COLOR_RGB2LAB).astype(np.float32)[0]

    src_mean = src_lab.mean(axis=0)
    dst_mean = dst_lab.mean(axis=0)
    src_std = np.maximum(src_lab.std(axis=0), 4.0)
    dst_std = np.maximum(dst_lab.std(axis=0), 4.0)
    ratio = np.clip(dst_std / src_std, 0.78, 1.25)
    matched_lab = (src_lab - src_mean) * (0.45 + 0.55 * ratio) + (0.25 * src_mean + 0.75 * dst_mean)
    return cv2.cvtColor(
        np.clip(matched_lab, 0, 255).astype(np.uint8).reshape(1, -1, 3),
        cv2.COLOR_LAB2RGB,
    )[0].astype(np.float32)


def _clean_hanging_hair(canvas_rgba: np.ndarray, repair_fn=None) -> np.ndarray:
    """Inpaint long hair hanging below the jawline (neck, collar, shoulders) using MediaPipe Hair Segmenter.

    Keeps the face (eyes, nose, mouth, cheeks) untouched while preventing long/shoulder-length hair
    from painting dark smears onto the 3D rig's neck, collar, and upper shirt under modular 3D hair.
    """
    try:
        from .hair_sculpt import _segment_hair_on_canvas

        hair_mask, _ = _segment_hair_on_canvas(canvas_rgba)
        if not np.any(hair_mask):
            return canvas_rgba

        # Only clean hair hanging BELOW the jawline (world Y < 1.545m -> neck, collar, upper shoulders)
        _, jaw_y_arr = world_to_canvas(np.array([0.0]), np.array([1.545]))
        jaw_y = int(np.clip(round(float(jaw_y_arr[0])), 0, CANVAS_H - 1))

        hang_mask = np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint8)
        hang_mask[jaw_y:, :] = (hair_mask[jaw_y:, :] & (canvas_rgba[jaw_y:, :, 3] > 60)).astype(np.uint8) * 255
        if np.count_nonzero(hang_mask) < 40:
            return canvas_rgba

        # Dilate slightly to catch dark hair fringe around neck/collar
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        hang_dilated = cv2.dilate(hang_mask, k)
        # Keep inpainting strictly inside the foreground silhouette
        hang_dilated[canvas_rgba[:, :, 3] <= 60] = 0
        if np.count_nonzero(hang_dilated) < 40:
            return canvas_rgba

        out = canvas_rgba.copy()
        if repair_fn:
            rgb_inpainted = repair_fn(out[:, :, :3], hang_dilated)
        else:
            rgb_inpainted = cv2.inpaint(out[:, :, :3], hang_dilated, inpaintRadius=9, flags=cv2.INPAINT_TELEA)
        out[:, :, :3] = rgb_inpainted
        return out
    except Exception:
        return canvas_rgba


def _balance_seam(front, back, confidence, nz, width):
    """Feather a robust exposure correction around the body seam, preserving hue."""
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    a, b = front @ weights, back @ weights
    valid = (confidence > 0.65) & (a > 28) & (b > 28) & (a < 235) & (b < 235)
    # Ignore dissimilar clothing colors and front-only prints.
    chroma = front / np.maximum(a[:, None], 1) - back / np.maximum(b[:, None], 1)
    valid &= np.max(np.abs(chroma), axis=1) < 0.25
    if np.count_nonzero(valid) < 24:
        return front, back
    ratio = np.clip(np.median(a[valid] / b[valid]), 0.75, 1.333)
    taper = np.clip(1 - np.abs(nz) / width, 0, 1)
    gain = np.power(ratio, 0.5 * taper * taper * (3 - 2 * taper))[:, None]
    return front / gain, back * gain


def bake_psx_texture(
    rig: RigMeshData,
    front_canvas_rgba: np.ndarray | None,
    back_canvas_rgba: np.ndarray | None,
    style: PSXStyleParams,
    face_closeup_rgba: np.ndarray | None = None,
    face_views: dict[str, np.ndarray] | None = None,
    ai_status: set[str] | None = None,
) -> np.ndarray:
    """Bake aligned front & back photos + multi-angle FaceID head scan onto the rig's 256x256 UV map."""
    if front_canvas_rgba is None and back_canvas_rgba is None:
        raise ValueError("At least one photo (front or back) is required to bake a texture.")

    status = ai_status if ai_status is not None else set()
    have_front = front_canvas_rgba is not None

    def repair(rgb, mask):
        try:
            result = texture_ai.inpaint(rgb, mask)
            status.add("LaMa")
            return result
        except Exception:
            status.add("LaMa unavailable - used OpenCV")
            return cv2.inpaint(rgb, mask, 5, cv2.INPAINT_TELEA)

    repair_fn = repair if style.ai_repair else None
    if front_canvas_rgba is None:
        front_canvas_rgba = cv2.flip(back_canvas_rgba, 1)
    if back_canvas_rgba is None:
        back_canvas_rgba = cv2.flip(front_canvas_rgba, 1)

    front_clean = _repair_small_gaps(_clean_hanging_hair(front_canvas_rgba, repair_fn), repair_fn)
    back_clean = _repair_small_gaps(_clean_hanging_hair(back_canvas_rgba, repair_fn), repair_fn)
    if style.ai_repair and not status:
        status.add("No large repair mask")

    views = dict(face_views or {})
    if face_closeup_rgba is not None:
        views.setdefault("center", face_closeup_rgba)
    if style.face_restore > 0:
        try:
            if views.get("center") is not None:
                views["center"] = texture_ai.restore_face(views["center"], style.face_restore)
                status.add("GFPGAN")
            elif have_front:
                # Same physical bounds and eye line as the aligned center close-up.
                x, y = world_to_canvas(np.array([-.095, .095]), np.array([1.695, 1.465]))
                region = np.s_[round(y[0]):round(y[1]), round(x[0]):round(x[1])]
                crop = front_clean[region]
                if np.mean(crop[:, :, 3] > 90) > .25:
                    front_clean = front_clean.copy()
                    front_clean[region] = texture_ai.restore_face(crop, style.face_restore)
                    status.add("GFPGAN")
                else:
                    status.add("Face area empty")
            else:
                status.add("Front photo needed")
        except Exception:
            status.add("GFPGAN unavailable - used original")

    front_rgb, front_conf = _voronoi_fill_foreground(
        front_clean,
        edge_inset=style.edge_inset,
        shadow_lift=style.shadow_lift,
        denoise=style.denoise,
    )
    back_rgb, back_conf = _voronoi_fill_foreground(
        back_clean,
        edge_inset=style.edge_inset,
        shadow_lift=style.shadow_lift,
        denoise=style.denoise,
    )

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

    # On the head/face (Y >= 1.47), push the front/back transition behind the ears (nz in [-0.28, +0.02])
    # so dark back-of-head hair NEVER bleeds forward onto the cheeks, temples, or jawline!
    is_head_px = pos[:, 1] >= 1.47
    if np.any(is_head_px):
        th = np.clip((nz[is_head_px] + 0.28) / 0.30, 0.0, 1.0)
        w_front[is_head_px] = th * th * (3.0 - 2.0 * th)

    w_back = 1.0 - w_front

    # Bias toward whichever side actually had solid interior pixels at the side seam (body only; keep head pure front)
    side_zone = (nz > -blend_w) & (nz < blend_w) & (~is_head_px)
    if np.any(side_zone):
        c_front[side_zone], c_back[side_zone] = _balance_seam(
            c_front[side_zone], c_back[side_zone],
            np.minimum(w_front_conf[side_zone], w_back_conf[side_zone]), nz[side_zone], blend_w,
        )
        wf = w_front[side_zone] * (0.20 + 0.80 * w_front_conf[side_zone])
        wb = w_back[side_zone] * (0.20 + 0.80 * w_back_conf[side_zone])
        denom = np.maximum(wf + wb, 1e-5)
        w_front[side_zone] = wf / denom
        w_back[side_zone] = wb / denom

    blended = c_front * w_front[:, None] + c_back * w_back[:, None]

    # 1. Center close-up face: LAB color-matched & elliptically feathered onto front face (eyes/nose/mouth)
    if "center" in views and views["center"] is not None:
        face_rgb = _lift_shadows_and_denoise(
            views["center"][:, :, :3],
            foreground=views["center"][:, :, 3] > 90 if views["center"].shape[2] == 4 else np.ones(views["center"].shape[:2], bool),
            shadow_lift=style.shadow_lift * 0.65,
            denoise=style.denoise * 0.35,
        )
        fh, fw = face_rgb.shape[:2]
        in_face = (
            (pos[:, 1] >= 1.485)
            & (pos[:, 1] <= 1.665)
            & (np.abs(pos[:, 0]) <= 0.088)
            & (nz > 0.22)
        )
        if np.any(in_face):
            u_f = (pos[in_face, 0] + 0.095) / 0.190
            v_f = 1.0 - (pos[in_face, 1] - 1.465) / 0.230
            c_face = _bilinear_sample(face_rgb, u_f * (fw - 1), v_f * (fh - 1))
            matched_rgb = _reinhard_lab_match(c_face, blended[in_face])

            rx = pos[in_face, 0] / 0.078
            ry = (pos[in_face, 1] - 1.572) / 0.082
            rad = np.sqrt(rx * rx + ry * ry)
            oval_w = np.clip((1.08 - rad) / 0.42, 0.0, 1.0)
            oval_w = oval_w * oval_w * (3.0 - 2.0 * oval_w)
            norm_w = np.clip((nz[in_face] - 0.22) / 0.35, 0.0, 1.0)
            w_face = oval_w * norm_w
            blended[in_face] = blended[in_face] * (1.0 - w_face[:, None]) + matched_rgb * w_face[:, None]

    # 2. Side profile views ('left' turn -> right ear/sideburn on -X; 'right' turn -> left ear/sideburn on +X)
    # Strictly restricted to the rear-cheek/ear zone (z <= 0.025, side_dot > 0.52) and only sampling the ear/sideburn
    # slice of the side photo so the nose/mouth NEVER smear onto the cheek!
    nx = norm[:, 0]
    ny = norm[:, 1]
    for side_key, target_nx_sign in (("left", -1.0), ("right", 1.0)):
        v_img = views.get(side_key)
        if v_img is None:
            continue
        side_rgb = _lift_shadows_and_denoise(
            v_img[:, :, :3],
            foreground=v_img[:, :, 3] > 90 if v_img.shape[2] == 4 else np.ones(v_img.shape[:2], bool),
            shadow_lift=style.shadow_lift * 0.65,
            denoise=style.denoise * 0.35,
        )
        sh, sw = side_rgb.shape[:2]
        side_dot = nx * target_nx_sign
        # Exact ear/temple height on male_casual.fbx is Y in [1.545, 1.665] (strictly above neck!)
        in_side = (
            (pos[:, 1] >= 1.540)
            & (pos[:, 1] <= 1.675)
            & (side_dot > 0.55)
            & (pos[:, 2] >= -0.065)
            & (pos[:, 2] <= 0.022)
        )
        if np.any(in_side):
            # Map ear/temple Z (-0.065..+0.022) cleanly onto the ear/sideburn region around anchor u=0.46 / 0.54
            z_norm = np.clip((pos[in_side, 2] + 0.065) / 0.087, 0.0, 1.0)
            u_s = (0.30 + 0.28 * z_norm) if target_nx_sign < 0 else (0.70 - 0.28 * z_norm)
            v_s = 1.0 - (pos[in_side, 1] - 1.465) / 0.230
            c_side = _bilinear_sample(side_rgb, u_s * (sw - 1), v_s * (sh - 1))
            matched_side = _reinhard_lab_match(c_side, blended[in_side])

            y_fade = np.clip((pos[in_side, 1] - 1.540) / 0.025, 0.0, 1.0)
            z_fade = np.clip((0.022 - pos[in_side, 2]) / 0.028, 0.0, 1.0)
            w_side = np.clip((side_dot[in_side] - 0.55) / 0.30, 0.0, 1.0) * z_fade * y_fade
            w_side = w_side * w_side * (3.0 - 2.0 * w_side) * 0.78
            blended[in_side] = blended[in_side] * (1.0 - w_side[:, None]) + matched_side * w_side[:, None]

    # 3. Chin-up view ('up') -> clean chin underside & upper neck (eliminates under-chin shadow!)
    if "up" in views and views["up"] is not None:
        up_rgb = _lift_shadows_and_denoise(
            views["up"][:, :, :3],
            foreground=views["up"][:, :, 3] > 90 if views["up"].shape[2] == 4 else np.ones(views["up"].shape[:2], bool),
            shadow_lift=style.shadow_lift * 0.65,
            denoise=style.denoise * 0.35,
        )
        uh, uw = up_rgb.shape[:2]
        in_chin = (
            (pos[:, 1] >= 1.435)
            & (pos[:, 1] <= 1.535)
            & (np.abs(pos[:, 0]) <= 0.085)
            & ((ny < -0.15) | ((pos[:, 1] <= 1.495) & (nz > 0.10)))
        )
        if np.any(in_chin):
            u_u = (pos[in_chin, 0] + 0.095) / 0.190
            v_u = 1.0 - (pos[in_chin, 1] - 1.435) / 0.180
            c_up = _bilinear_sample(up_rgb, u_u * (uw - 1), v_u * (uh - 1))
            matched_up = _reinhard_lab_match(c_up, blended[in_chin])

            w_up = np.clip((1.535 - pos[in_chin, 1]) / 0.06, 0.0, 1.0) * 0.78
            blended[in_chin] = blended[in_chin] * (1.0 - w_up[:, None]) + matched_up * w_up[:, None]

    raw_tex = np.zeros((UV_SIZE, UV_SIZE, 3), dtype=np.uint8)
    raw_tex[mask] = np.clip(np.round(blended), 0, 255).astype(np.uint8)

    # Identify front face pixels in UV space for face-priority sharpness & resolution
    face_uv_mask = np.zeros((UV_SIZE, UV_SIZE), dtype=bool)
    is_face_px = (pos[:, 1] >= 1.45) & (pos[:, 1] <= 1.72) & (nz > 0.10)
    mask_ys, mask_xs = np.where(mask)
    face_uv_mask[mask_ys[is_face_px], mask_xs[is_face_px]] = True

    # Dilate UV islands to eliminate dark mip/edge seams
    padded = _dilate_uv_islands(raw_tex, mask, iterations=10)

    # Apply PSX era graphic style with face-priority detail
    psx_rgb = _apply_psx_style(padded, face_uv_mask, style)

    psx_rgba = np.dstack([psx_rgb, np.full((UV_SIZE, UV_SIZE), 255, dtype=np.uint8)])
    return psx_rgba
