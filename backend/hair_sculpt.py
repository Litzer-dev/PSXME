"""Automatic 3D hair silhouette estimation from segmented front & back photos for male_casual.fbx."""

from __future__ import annotations

import numpy as np

from .fbx_mesh import CANVAS_H, CANVAS_W, PROJ_X_MAX, PROJ_X_MIN, PROJ_Y_MAX, PROJ_Y_MIN, world_to_canvas

# Default male_casual.fbx head crown height and temple half-width (meters)
RIG_CROWN_Y = 1.726
RIG_HEAD_HALF_W = 0.088
RIG_NECK_Y = 1.455


def _canvas_y_to_world(py: float) -> float:
    v = 1.0 - (py / (CANVAS_H - 1.0))
    return PROJ_Y_MIN + v * (PROJ_Y_MAX - PROJ_Y_MIN)


def _canvas_x_to_world(px: float) -> float:
    u = px / (CANVAS_W - 1.0)
    return PROJ_X_MIN + u * (PROJ_X_MAX - PROJ_X_MIN)


def estimate_hair_profile(
    front_canvas_rgba: np.ndarray | None,
    back_canvas_rgba: np.ndarray | None,
) -> dict:
    """Measure the user's real hair height, width profile, and back length from aligned cutout masks."""
    default_profile = {
        "detected": False,
        "crown_dy": 0.0,
        "width_scale": 1.0,
        "back_length": 0.0,
        "back_volume_dz": 0.0,
        "slice_y": [],
        "slice_half_w": [],
    }
    if front_canvas_rgba is None and back_canvas_rgba is None:
        return default_profile

    ref = front_canvas_rgba if front_canvas_rgba is not None else back_canvas_rgba
    alpha_f = ref[:, :, 3] > 95

    # Inspect the head vertical band in canvas pixels: world Y in [1.44, 1.83]
    _, py_hi = world_to_canvas(np.array([0.0]), np.array([1.83]))
    _, py_lo = world_to_canvas(np.array([0.0]), np.array([1.44]))
    y_top_px = int(np.clip(round(float(py_hi[0])), 0, CANVAS_H - 1))
    y_bot_px = int(np.clip(round(float(py_lo[0])), 0, CANVAS_H - 1))

    # Restrict horizontal search to head region X in [-0.26, +0.26] (excludes wide raised hands)
    px_l, _ = world_to_canvas(np.array([-0.26]), np.array([1.60]))
    px_r, _ = world_to_canvas(np.array([0.26]), np.array([1.60]))
    x_l_px = int(np.clip(round(float(px_l[0])), 0, CANVAS_W - 1))
    x_r_px = int(np.clip(round(float(px_r[0])), 0, CANVAS_W - 1))

    head_mask = alpha_f[y_top_px:y_bot_px, x_l_px:x_r_px]
    if np.count_nonzero(head_mask) < 400:
        return default_profile

    ys, xs = np.where(head_mask)
    top_hair_py = float(y_top_px + np.percentile(ys, 1.0))
    user_crown_y = _canvas_y_to_world(top_hair_py)
    raw_crown_dy = user_crown_y - RIG_CROWN_Y
    # Deadzone normal short/medium hair (±2.5cm) so ordinary hairstyles stay smooth & natural without crown bumps
    if abs(raw_crown_dy) < 0.025:
        crown_dy = 0.0
    else:
        crown_dy = float(np.clip((raw_crown_dy - np.sign(raw_crown_dy) * 0.025) * 0.65, -0.025, 0.065))

    # Sample horizontal hair half-widths across 10 vertical slices from y=1.46 to y=1.74
    slice_ys = np.linspace(1.46, 1.74, 10)
    slice_half_ws = []
    upper_widths = []

    for sy in slice_ys:
        _, py = world_to_canvas(np.array([0.0]), np.array([sy]))
        iy = int(np.clip(round(float(py[0])), 0, CANVAS_H - 1))
        row = alpha_f[iy, x_l_px:x_r_px]
        if np.any(row):
            r_xs = np.where(row)[0] + x_l_px
            w_l = abs(_canvas_x_to_world(float(r_xs[0])))
            w_r = abs(_canvas_x_to_world(float(r_xs[-1])))
            hw = 0.5 * (w_l + w_r)
        else:
            hw = 0.0
        slice_half_ws.append(round(float(hw), 4))
        if 1.58 <= sy <= 1.70 and hw > 0.04:
            upper_widths.append(hw)

    if upper_widths:
        mean_hw = float(np.mean(upper_widths))
        raw_ws = mean_hw / RIG_HEAD_HALF_W
        # Deadzone normal head widths (0.90..1.14) so short hair doesn't puff out the temples
        if 0.90 <= raw_ws <= 1.14:
            width_scale = 1.0
        else:
            width_scale = float(np.clip(1.0 + (raw_ws - 1.0) * 0.55, 0.90, 1.32))
    else:
        width_scale = 1.0

    # Estimate back/long hair from back silhouette (neck region y in [1.34, 1.48] being wider than a bare neck)
    back_length = 0.0
    if back_canvas_rgba is not None:
        alpha_b = back_canvas_rgba[:, :, 3] > 95
        _, py_neck_hi = world_to_canvas(np.array([0.0]), np.array([1.48]))
        _, py_neck_lo = world_to_canvas(np.array([0.0]), np.array([1.39]))
        ny0 = int(np.clip(round(float(py_neck_hi[0])), 0, CANVAS_H - 1))
        ny1 = int(np.clip(round(float(py_neck_lo[0])), 0, CANVAS_H - 1))
        neck_widths = []
        for iy in range(ny0, max(ny0 + 1, ny1)):
            row = alpha_b[iy, x_l_px:x_r_px]
            if np.any(row):
                r_xs = np.where(row)[0] + x_l_px
                hw = 0.5 * (abs(_canvas_x_to_world(float(r_xs[0]))) + abs(_canvas_x_to_world(float(r_xs[-1]))))
                neck_widths.append(hw)
        if neck_widths:
            neck_hw = float(np.median(neck_widths))
            # Bare neck half-width is ~0.060m; long hair covering neck is >= 0.095m
            if neck_hw > 0.088:
                back_length = float(np.clip((neck_hw - 0.085) / 0.075, 0.0, 1.0))

    # Back volume scales gently with overall hair puffiness (crown + width)
    puff = max(0.0, crown_dy * 0.5) + max(0.0, (width_scale - 1.0) * 0.05)
    back_volume_dz = float(np.clip(-puff, -0.055, 0.02))

    return {
        "detected": True,
        "crown_dy": round(crown_dy, 4),
        "width_scale": round(width_scale, 3),
        "back_length": round(back_length, 3),
        "back_volume_dz": round(back_volume_dz, 4),
        "slice_y": [round(float(y), 3) for y in slice_ys],
        "slice_half_w": slice_half_ws,
    }
