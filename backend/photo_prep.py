"""High-accuracy photo cutout (BiRefNet/ISNet/U2Net), MediaPipe Heavy pose alignment, and TPS body warp."""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps
from scipy.interpolate import RBFInterpolator

from .fbx_mesh import CANVAS_H, CANVAS_W, world_to_canvas
from .hardware import HARDWARE

# Supported local rembg models ordered by quality/speed
CUTOUT_MODELS = {
    "birefnet-portrait": "birefnet-portrait",
    "isnet-general-use": "isnet-general-use",
    "u2net_human_seg": "u2net_human_seg",
    "u2netp": "u2netp",
}
DEFAULT_CUTOUT_MODEL = "birefnet-portrait"

_REMBG_SESSIONS: dict[str, object] = {}
_STATIC_POSE_HEAVY = None

# MediaPipe landmark indices used for pose-guided alignment & body warp
LM_NOSE = 0
LM_L_EYE = 2
LM_R_EYE = 5
LM_MOUTH_L = 9
LM_MOUTH_R = 10
LM_L_SHOULDER = 11
LM_R_SHOULDER = 12
LM_L_ELBOW = 13
LM_R_ELBOW = 14
LM_L_WRIST = 15
LM_R_WRIST = 16
LM_L_HIP = 23
LM_R_HIP = 24
LM_L_KNEE = 25
LM_R_KNEE = 26
LM_L_ANKLE = 27
LM_R_ANKLE = 28

# Exact anatomical anchor positions in normalized 1.73m world (X, Y) meters
# 'pack'    = PSX Male Pack (Male 1-4) & PSX Female Pack (Female 1-4) — narrower tucked arms & stance
# 'classic' = Legacy male_casual.fbx — wider A-pose arms & stance
RIG_LANDMARK_PROFILES: dict[str, dict[int, tuple[float, float]]] = {
    "pack": {
        LM_NOSE: (0.000, 1.560),
        LM_L_EYE: (0.025, 1.595),
        LM_R_EYE: (-0.025, 1.595),
        LM_MOUTH_L: (0.019, 1.530),
        LM_MOUTH_R: (-0.019, 1.530),
        LM_L_SHOULDER: (0.172, 1.400),
        LM_R_SHOULDER: (-0.172, 1.400),
        LM_L_ELBOW: (0.202, 1.135),
        LM_R_ELBOW: (-0.202, 1.135),
        LM_L_WRIST: (0.208, 0.885),
        LM_R_WRIST: (-0.208, 0.885),
        LM_L_HIP: (0.098, 0.945),
        LM_R_HIP: (-0.098, 0.945),
        LM_L_KNEE: (0.092, 0.505),
        LM_R_KNEE: (-0.092, 0.505),
        LM_L_ANKLE: (0.092, 0.085),
        LM_R_ANKLE: (-0.092, 0.085),
    },
    "classic": {
        LM_NOSE: (0.000, 1.5585),
        LM_L_EYE: (0.0265, 1.5985),
        LM_R_EYE: (-0.0265, 1.5985),
        LM_MOUTH_L: (0.020, 1.5344),
        LM_MOUTH_R: (-0.020, 1.5344),
        LM_L_SHOULDER: (0.185, 1.375),
        LM_R_SHOULDER: (-0.185, 1.375),
        LM_L_ELBOW: (0.255, 1.105),
        LM_R_ELBOW: (-0.255, 1.105),
        LM_L_WRIST: (0.295, 0.840),
        LM_R_WRIST: (-0.295, 0.840),
        LM_L_HIP: (0.105, 0.910),
        LM_R_HIP: (-0.105, 0.910),
        LM_L_KNEE: (0.108, 0.485),
        LM_R_KNEE: (-0.108, 0.485),
        LM_L_ANKLE: (0.115, 0.085),
        LM_R_ANKLE: (-0.115, 0.085),
    },
}
RIG_WORLD_LANDMARKS = RIG_LANDMARK_PROFILES["pack"]


@dataclass
class AlignParams:
    scale: float = 1.0
    offset_x: float = 0.0      # Normalized canvas units (-1..1)
    offset_y: float = 0.0      # Normalized canvas units (-1..1)
    stretch_x: float = 1.0     # Horizontal width adjustment (0.6..1.5)
    flip_x: bool = False
    pose_warp: float = 0.92    # 0.0 = rigid align only, 1.0 = exact TPS joint lock to rig


def _get_rembg_session(model_name: str):
    key = CUTOUT_MODELS.get(model_name, DEFAULT_CUTOUT_MODEL)
    if key not in _REMBG_SESSIONS:
        from rembg import new_session
        _REMBG_SESSIONS[key] = new_session(key, providers=HARDWARE.ort_providers)
    return _REMBG_SESSIONS[key]


def _get_static_pose_heavy():
    global _STATIC_POSE_HEAVY
    if _STATIC_POSE_HEAVY is None:
        _STATIC_POSE_HEAVY = mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=2,  # Heavy BlazePose for maximum landmark accuracy
            enable_segmentation=False,
            min_detection_confidence=0.45,
        )
    return _STATIC_POSE_HEAVY


def _refine_cutout_rgba(rgba: np.ndarray) -> np.ndarray:
    """Clean stray background blobs, tighten halo edges, and decontaminate edge colors."""
    out = rgba.copy()
    alpha = out[:, :, 3]
    binary = (alpha > 45).astype(np.uint8)

    # Keep only the largest connected foreground component (removes stray room objects)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels > 2:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        keep = (labels == largest).astype(np.uint8)
        # Soft feather on the kept mask so anti-aliased hair edges remain smooth
        keep_soft = cv2.GaussianBlur(keep.astype(np.float32), (5, 5), 1.2)
        alpha = np.clip(alpha.astype(np.float32) * keep_soft, 0, 255).astype(np.uint8)

    # Slight matte tightening to eliminate faint semi-transparent background halos
    alpha_f = alpha.astype(np.float32) / 255.0
    alpha_f = np.clip((alpha_f - 0.08) / 0.86, 0.0, 1.0)
    alpha_clean = np.round(alpha_f * 255.0).astype(np.uint8)

    # Edge color decontamination: replace semi-transparent fringe RGB with nearest solid interior RGB
    solid = alpha_clean > 210
    fringe = (alpha_clean > 10) & (~solid)
    if np.any(solid) and np.any(fringe):
        inv_solid = (~solid).astype(np.uint8)
        _, lbls = cv2.distanceTransformWithLabels(
            inv_solid, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        s_ys, s_xs = np.where(solid)
        f_ys, f_xs = np.where(fringe)
        idx = np.clip(lbls[f_ys, f_xs] - 1, 0, len(s_ys) - 1)
        out[f_ys, f_xs, :3] = out[s_ys[idx], s_xs[idx], :3]

    out[:, :, 3] = alpha_clean
    return out


def load_and_segment_photo(
    image_bytes: bytes,
    remove_bg: bool = True,
    cutout_model: str = DEFAULT_CUTOUT_MODEL,
) -> np.ndarray:
    """Load an image, apply EXIF orientation, and run high-accuracy background cutout with edge refinement."""
    pil_img = Image.open(io.BytesIO(image_bytes))
    pil_img = ImageOps.exif_transpose(pil_img)

    max_dim = 1280
    if max(pil_img.size) > max_dim:
        pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    has_meaningful_alpha = False
    if pil_img.mode == "RGBA":
        alpha = np.asarray(pil_img.getchannel("A"))
        if np.any(alpha < 245) and np.any(alpha > 10):
            has_meaningful_alpha = True

    if remove_bg and not has_meaningful_alpha:
        from rembg import remove
        pil_rgb = pil_img.convert("RGB")
        # Try requested heavy model first, fall back cleanly to u2netp if download fails offline
        tried = [cutout_model]
        if cutout_model != "u2netp":
            tried.append("u2netp")
        rgba = None
        for m_name in tried:
            try:
                session = _get_rembg_session(m_name)
                out_img = remove(pil_rgb, session=session, post_process_mask=True)
                rgba = np.asarray(out_img.convert("RGBA"), dtype=np.uint8)
                rgba = _refine_cutout_rgba(rgba)
                break
            except Exception:
                continue
        if rgba is None:
            rgba = np.asarray(pil_img.convert("RGBA"), dtype=np.uint8)
    else:
        rgba = np.asarray(pil_img.convert("RGBA"), dtype=np.uint8)

    return rgba


def detect_photo_landmarks(rgba: np.ndarray) -> dict[int, tuple[float, float, float]]:
    """Run MediaPipe Pose Heavy (model_complexity=2) on a photo to extract pixel-space body landmarks."""
    h, w = rgba.shape[:2]
    # Composite onto neutral mid-grey so transparent background doesn't confuse the pose model
    alpha_f = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
    rgb = np.round(rgba[:, :, :3].astype(np.float32) * alpha_f + 128.0 * (1.0 - alpha_f)).astype(np.uint8)

    pose = _get_static_pose_heavy()
    res = pose.process(rgb)
    if not res.pose_landmarks:
        return {}

    lms = res.pose_landmarks.landmark
    out: dict[int, tuple[float, float, float]] = {}
    for idx in RIG_WORLD_LANDMARKS.keys():
        lm = lms[idx]
        out[idx] = (float(lm.x * w), float(lm.y * h), float(lm.visibility))
    return out


def _get_rig_canvas_landmarks(is_back: bool, profile: str = "pack") -> dict[int, tuple[float, float]]:
    """Project the active rig's anatomical anchors into (CANVAS_W, CANVAS_H) pixel space."""
    table = RIG_LANDMARK_PROFILES.get(profile, RIG_LANDMARK_PROFILES["pack"])
    res: dict[int, tuple[float, float]] = {}
    for idx, (wx, wy) in table.items():
        cx, cy = world_to_canvas(np.array([wx]), np.array([wy]), is_back=is_back)
        res[idx] = (float(cx[0]), float(cy[0]))
    return res


def compute_auto_align(
    rgba: np.ndarray,
    rig_bounds: dict,
    landmarks: dict[int, tuple[float, float, float]] | None = None,
    is_back: bool = False,
    rig_profile: str = "pack",
) -> AlignParams:
    """Compute pose-guided auto-alignment placing head/shoulders/hips/ankles onto the active rig."""
    h, w = rgba.shape[:2]
    base_scale = CANVAS_H / float(h)

    # 1. Prefer high-accuracy pose-landmark alignment when shoulders & ankles are detected
    if landmarks:
        needed = [LM_L_SHOULDER, LM_R_SHOULDER, LM_L_ANKLE, LM_R_ANKLE]
        if all(idx in landmarks and landmarks[idx][2] >= 0.35 for idx in needed):
            rig_lm = _get_rig_canvas_landmarks(is_back=is_back, profile=rig_profile)

            # Vertical span: shoulders (or nose if visible) to ankles
            sh_y_src = 0.5 * (landmarks[LM_L_SHOULDER][1] + landmarks[LM_R_SHOULDER][1])
            an_y_src = 0.5 * (landmarks[LM_L_ANKLE][1] + landmarks[LM_R_ANKLE][1])
            sh_y_dst = 0.5 * (rig_lm[LM_L_SHOULDER][1] + rig_lm[LM_R_SHOULDER][1])
            an_y_dst = 0.5 * (rig_lm[LM_L_ANKLE][1] + rig_lm[LM_R_ANKLE][1])

            src_span_y = max(20.0, an_y_src - sh_y_src)
            dst_span_y = max(20.0, an_y_dst - sh_y_dst)
            px_scale = dst_span_y / src_span_y
            scale = px_scale / base_scale

            # Horizontal width fit using shoulder width
            sh_w_src = abs(landmarks[LM_L_SHOULDER][0] - landmarks[LM_R_SHOULDER][0])
            sh_w_dst = abs(rig_lm[LM_L_SHOULDER][0] - rig_lm[LM_R_SHOULDER][0])
            stretch_x = 1.0
            if sh_w_src > 10.0:
                stretch_x = float(np.clip(sh_w_dst / (sh_w_src * px_scale), 0.78, 1.28))

            # Center X/Y using torso midpoint (shoulders + hips if available)
            if LM_L_HIP in landmarks and LM_R_HIP in landmarks:
                cx_src = 0.25 * (
                    landmarks[LM_L_SHOULDER][0]
                    + landmarks[LM_R_SHOULDER][0]
                    + landmarks[LM_L_HIP][0]
                    + landmarks[LM_R_HIP][0]
                )
            else:
                cx_src = 0.5 * (landmarks[LM_L_SHOULDER][0] + landmarks[LM_R_SHOULDER][0])

            cy_src = 0.5 * (sh_y_src + an_y_src)
            cy_dst = 0.5 * (sh_y_dst + an_y_dst)

            dx_px = (CANVAS_W * 0.5) - (cx_src - w * 0.5) * (px_scale * stretch_x) - CANVAS_W * 0.5
            dy_px = cy_dst - (cy_src - h * 0.5) * px_scale - CANVAS_H * 0.5

            return AlignParams(
                scale=float(np.clip(scale, 0.25, 4.0)),
                offset_x=float(np.clip(dx_px / CANVAS_W, -0.8, 0.8)),
                offset_y=float(np.clip(dy_px / CANVAS_H, -0.8, 0.8)),
                stretch_x=round(stretch_x, 3),
                flip_x=False,
                pose_warp=0.92,
            )

    # 2. Fallback: alpha silhouette bounding box alignment
    alpha = rgba[:, :, 3]
    fg = alpha > 40
    if np.count_nonzero(fg) < (h * w * 0.01):
        y0, y1, x0, x1 = 0, h - 1, 0, w - 1
    else:
        ys, xs = np.where(fg)
        y0 = int(np.percentile(ys, 0.5))
        y1 = int(np.percentile(ys, 99.5))
        x0 = int(np.percentile(xs, 1.0))
        x1 = int(np.percentile(xs, 99.0))

    person_h = max(1, y1 - y0)
    person_w = max(1, x1 - x0)
    person_cx = (x0 + x1) * 0.5
    person_cy = (y0 + y1) * 0.5

    target_y_top = rig_bounds["y_top"] * CANVAS_H
    target_y_bot = rig_bounds["y_bot"] * CANVAS_H
    target_h = target_y_bot - target_y_top
    target_cy = (target_y_top + target_y_bot) * 0.5
    target_cx = CANVAS_W * 0.5

    needed_px_scale = target_h / float(person_h)
    scale = needed_px_scale / base_scale

    dx_px = target_cx - (person_cx - w * 0.5) * (base_scale * scale) - CANVAS_W * 0.5
    dy_px = target_cy - (person_cy - h * 0.5) * (base_scale * scale) - CANVAS_H * 0.5

    rig_w_px = (rig_bounds["x_max"] - rig_bounds["x_min"]) * CANVAS_W
    scaled_w_px = person_w * (base_scale * scale)
    stretch_x = float(np.clip(rig_w_px / scaled_w_px, 0.85, 1.18)) if scaled_w_px > 10 else 1.0

    return AlignParams(
        scale=float(np.clip(scale, 0.25, 4.0)),
        offset_x=float(np.clip(dx_px / CANVAS_W, -0.8, 0.8)),
        offset_y=float(np.clip(dy_px / CANVAS_H, -0.8, 0.8)),
        stretch_x=round(stretch_x, 3),
        flip_x=False,
        pose_warp=0.92,
    )


def _apply_tps_pose_warp(
    warped_canvas: np.ndarray,
    src_canvas_pts: np.ndarray,
    dst_canvas_pts: np.ndarray,
    strength: float,
) -> np.ndarray:
    """Smooth Thin-Plate Spline warp aligning detected person joints onto male_casual.fbx joints."""
    if strength <= 0.01 or len(src_canvas_pts) < 4:
        return warped_canvas

    # Blend target positions between identity (src) and rig skeleton (dst) by strength
    blended_dst = src_canvas_pts + (dst_canvas_pts - src_canvas_pts) * float(np.clip(strength, 0.0, 1.0))

    # Clamp extreme per-point displacements so outlier limbs never fold the image
    delta = blended_dst - src_canvas_pts
    mag = np.linalg.norm(delta, axis=1, keepdims=True)
    max_shift = 144.0
    scale_down = np.where(mag > max_shift, max_shift / np.maximum(mag, 1e-5), 1.0)
    blended_dst = src_canvas_pts + delta * scale_down

    # Add 4 fixed canvas corners so the outer warp stays smooth and well-behaved
    corners = np.array(
        [[0.0, 0.0], [CANVAS_W - 1.0, 0.0], [0.0, CANVAS_H - 1.0], [CANVAS_W - 1.0, CANVAS_H - 1.0]],
        dtype=np.float32,
    )
    ctrl_dst = np.vstack([blended_dst, corners])
    ctrl_disp = np.vstack([src_canvas_pts - blended_dst, np.zeros_like(corners)])

    # Inverse mapping (dst -> src) for cv2.remap evaluated on a fast 48x96 coarse grid
    rbf = RBFInterpolator(ctrl_dst, ctrl_disp, kernel="thin_plate_spline", smoothing=120.0)

    gw, gh = 48, 96
    gx = np.linspace(0, CANVAS_W - 1, gw, dtype=np.float32)
    gy = np.linspace(0, CANVAS_H - 1, gh, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(gx, gy)
    pts = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)

    disp = rbf(pts).reshape(gh, gw, 2).astype(np.float32)
    disp_full = cv2.resize(disp, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_CUBIC)

    full_x, full_y = np.meshgrid(
        np.arange(CANVAS_W, dtype=np.float32),
        np.arange(CANVAS_H, dtype=np.float32),
    )
    map_x = full_x + disp_full[:, :, 0]
    map_y = full_y + disp_full[:, :, 1]

    return cv2.remap(
        warped_canvas,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def render_aligned_canvas(
    rgba: np.ndarray,
    align: AlignParams,
    landmarks: dict[int, tuple[float, float, float]] | None = None,
    is_back: bool = False,
    rig_profile: str = "pack",
) -> np.ndarray:
    """Warp the segmented RGBA photo onto the (CANVAS_H, CANVAS_W) rig canvas, applying per-rig TPS pose fit."""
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

    # Apply smooth pose-guided TPS warp if landmarks are available and pose_warp > 0
    if landmarks and align.pose_warp > 0.01:
        rig_lm = _get_rig_canvas_landmarks(is_back=is_back, profile=rig_profile)
        src_pts = []
        dst_pts = []
        for idx, (lx, ly, vis) in landmarks.items():
            if vis < 0.40 or idx not in rig_lm:
                continue
            # Skip facial landmarks on back photo (face isn't visible)
            if is_back and idx in (LM_NOSE, LM_L_EYE, LM_R_EYE, LM_MOUTH_L, LM_MOUTH_R):
                continue
            px = (w - 1.0 - lx) if align.flip_x else lx
            cx = px * sx + tx
            cy = ly * sy + ty
            src_pts.append([cx, cy])
            dst_pts.append([rig_lm[idx][0], rig_lm[idx][1]])

        if len(src_pts) >= 5:
            warped = _apply_tps_pose_warp(
                warped,
                np.asarray(src_pts, dtype=np.float32),
                np.asarray(dst_pts, dtype=np.float32),
                strength=align.pose_warp,
            )

    return warped


def load_and_crop_face_closeup(image_bytes: bytes, angle: str = "center") -> np.ndarray:
    """Load a close-up face angle ('center'|'left'|'right'|'up') and align it precisely via FaceMesh."""
    pil_img = Image.open(io.BytesIO(image_bytes))
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    if max(pil_img.size) > 1280:
        pil_img.thumbnail((1280, 1280), Image.Resampling.LANCZOS)

    rgb = np.asarray(pil_img, dtype=np.uint8)
    h, w = rgb.shape[:2]
    out_w, out_h = 256, 310

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=False, min_detection_confidence=0.35
    ) as fm:
        res = fm.process(rgb)
        if res.multi_face_landmarks:
            lms = res.multi_face_landmarks[0].landmark
            forehead = np.array([lms[10].x * w, lms[10].y * h], dtype=np.float32)
            chin = np.array([lms[152].x * w, lms[152].y * h], dtype=np.float32)
            r_eye = np.array([lms[33].x * w, lms[33].y * h], dtype=np.float32)
            l_eye = np.array([lms[263].x * w, lms[263].y * h], dtype=np.float32)
            r_cheek = np.array([lms[234].x * w, lms[234].y * h], dtype=np.float32)
            l_cheek = np.array([lms[454].x * w, lms[454].y * h], dtype=np.float32)

            face_h = float(np.linalg.norm(chin - forehead))
            if face_h > 24.0:
                # Target vertical span: forehead (y=1.66) to chin (y=1.495) = 0.165m out of 0.230m -> 71.7% of out_h
                scale = (out_h * 0.715) / face_h
                eye_vec = l_eye - r_eye
                angle_deg = float(np.degrees(np.arctan2(eye_vec[1], eye_vec[0])))
                if abs(angle_deg) > 25.0:
                    angle_deg = 0.0

                if angle == "left":
                    # User turned head left -> right ear/tragus (r_cheek = landmark 234) sits at rig ear Y=1.574m
                    # On the 1.465..1.695 vertical crop, Y=1.574m is v = 1 - (1.574-1.465)/0.230 = 0.526
                    anchor = np.array([r_cheek[0], r_cheek[1]], dtype=np.float32)
                    dst_pt = np.array([out_w * 0.46, out_h * 0.526], dtype=np.float32)
                elif angle == "right":
                    # User turned head right -> left ear/tragus (l_cheek = landmark 454) sits at rig ear Y=1.574m
                    anchor = np.array([l_cheek[0], l_cheek[1]], dtype=np.float32)
                    dst_pt = np.array([out_w * 0.54, out_h * 0.526], dtype=np.float32)
                elif angle == "up":
                    # Tilted up -> center on chin & lower jaw
                    anchor = np.array([0.5 * (r_eye[0] + l_eye[0]), chin[1]], dtype=np.float32)
                    dst_pt = np.array([out_w * 0.50, out_h * 0.80], dtype=np.float32)
                else:
                    # Center front view -> lock eyes exactly onto rig eye sockets (Y=1.5985m -> v=0.420)
                    anchor = 0.5 * (r_eye + l_eye)
                    dst_pt = np.array([out_w * 0.50, out_h * 0.420], dtype=np.float32)

                mat = cv2.getRotationMatrix2D((float(anchor[0]), float(anchor[1])), angle_deg, scale)
                mat[0, 2] += float(dst_pt[0] - anchor[0])
                mat[1, 2] += float(dst_pt[1] - anchor[1])
                aligned = cv2.warpAffine(
                    rgb,
                    mat,
                    (out_w, out_h),
                    flags=cv2.INTER_LANCZOS4,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                return np.dstack([aligned, np.full((out_h, out_w), 255, dtype=np.uint8)])

    resized = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return np.dstack([resized, np.full((out_h, out_w), 255, dtype=np.uint8)])

