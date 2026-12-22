"""Local MediaPipe Pose body tracker and capture-quality evaluator for PSXME."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

# MediaPipe Pose landmark indices
NOSE = 0
L_EYE = 2
R_EYE = 5
L_SHOULDER = 11
R_SHOULDER = 12
L_ELBOW = 13
R_ELBOW = 14
L_WRIST = 15
R_WRIST = 16
L_HIP = 23
R_HIP = 24
L_KNEE = 25
R_KNEE = 26
L_ANKLE = 27
R_ANKLE = 28

KEY_INDICES = [
    NOSE,
    L_SHOULDER, R_SHOULDER,
    L_ELBOW, R_ELBOW,
    L_WRIST, R_WRIST,
    L_HIP, R_HIP,
    L_KNEE, R_KNEE,
    L_ANKLE, R_ANKLE,
]

SKELETON_EDGES = [
    (L_SHOULDER, R_SHOULDER),
    (L_SHOULDER, L_ELBOW),
    (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW),
    (R_ELBOW, R_WRIST),
    (L_SHOULDER, L_HIP),
    (R_SHOULDER, R_HIP),
    (L_HIP, R_HIP),
    (L_HIP, L_KNEE),
    (L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE),
    (R_KNEE, R_ANKLE),
]

_POSE_DETECTOR = None
_FACE_DETECTOR = None
_FACE_MESH = None
_PREV_LANDMARKS: dict[str, np.ndarray] = {}
_PREV_FACE_PTS: dict[str, np.ndarray] = {}


def _get_pose_detector():
    global _POSE_DETECTOR
    if _POSE_DETECTOR is None:
        _POSE_DETECTOR = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=2,  # Heavy BlazePose for superior body & back-view tracking
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )
    return _POSE_DETECTOR


def _get_face_mesh():
    global _FACE_MESH
    if _FACE_MESH is None:
        _FACE_MESH = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )
    return _FACE_MESH


def analyze_face_frame(
    bgr_frame: np.ndarray,
    target_angle: str = "center",
    session_id: str = "default",
) -> dict:
    """Analyze a close-up webcam frame with MediaPipe FaceMesh for FaceID-style multi-angle capture.

    target_angle: 'center' | 'left' | 'right' | 'up'
      - 'left'  = user turns head to their left  -> exposes their RIGHT cheek & ear (nx > 0 on rig)
      - 'right' = user turns head to their right -> exposes their LEFT cheek & ear  (nx < 0 on rig)
      - 'up'    = user tilts chin slightly up    -> exposes clean chin underside & neck
    """
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    mesh = _get_face_mesh()
    res = mesh.process(rgb)

    if not res.multi_face_landmarks:
        _PREV_FACE_PTS.pop(session_id, None)
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(np.mean(gray))
        return {
            "detected": False,
            "ready": False,
            "score": 0,
            "angle": target_angle,
            "yaw": 0.0,
            "pitch": 0.0,
            "guidance": "Step close so your face fills the ring",
            "checks": {
                "full_body": False,
                "facing": False,
                "pose": False,
                "quality": False,
                "stillness": False,
            },
            "metrics": {
                "sharpness": round(blur_var, 1),
                "brightness": round(brightness, 1),
                "motion": 1.0,
            },
            "keypoints": [],
        }

    lms = res.multi_face_landmarks[0].landmark

    # Key 3D FaceMesh landmarks:
    # 1=nose_tip, 10=forehead_top, 152=chin, 234=right_cheek_edge, 454=left_cheek_edge,
    # 33=right_eye_outer, 263=left_eye_outer, 13=mouth_center
    nose = lms[1]
    forehead = lms[10]
    chin = lms[152]
    r_cheek = lms[234]
    l_cheek = lms[454]
    r_eye = lms[33]
    l_eye = lms[263]
    mouth = lms[13]

    xs = [lm.x for lm in lms]
    ys = [lm.y for lm in lms]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    fh = ymax - ymin

    # Normalized head yaw (-1..+1):
    # On raw unmirrored frame: l_cheek.x > r_cheek.x.
    # Turning head to user's LEFT moves nose toward image RIGHT (higher x) -> yaw > 0.
    # Turning head to user's RIGHT moves nose toward image LEFT (lower x) -> yaw < 0.
    cheek_mid_x = 0.5 * (r_cheek.x + l_cheek.x)
    cheek_half = max(abs(l_cheek.x - r_cheek.x) * 0.5, 1e-4)
    yaw = float(np.clip((nose.x - cheek_mid_x) / cheek_half, -1.0, 1.0))

    # Normalized head pitch (-1..+1):
    # Tilting chin UP moves nose higher (smaller y) relative to forehead-chin midpoint -> pitch < 0.
    vert_mid_y = 0.5 * (forehead.y + chin.y)
    vert_half = max(abs(chin.y - forehead.y) * 0.5, 1e-4)
    pitch = float(np.clip((nose.y - vert_mid_y) / vert_half, -1.0, 1.0))

    # 1. Framing (close-up size & centered)
    good_size = 0.28 <= fh <= 0.80
    centered = (0.32 <= cx <= 0.68) and (0.22 <= cy <= 0.74)
    framing_ok = good_size and centered

    # 2. Target angle check (FaceID-style multi-angle verification)
    if target_angle == "center":
        angle_ok = abs(yaw) <= 0.16 and (-0.22 <= pitch <= 0.22)
    elif target_angle == "left":
        angle_ok = yaw >= 0.24 and abs(pitch) <= 0.30
    elif target_angle == "right":
        angle_ok = yaw <= -0.24 and abs(pitch) <= 0.30
    elif target_angle == "up":
        angle_ok = pitch <= -0.14 and abs(yaw) <= 0.22
    else:
        angle_ok = abs(yaw) <= 0.18

    # 3. Roll/level check (eyes roughly horizontal)
    level_ok = abs(l_eye.y - r_eye.y) <= 0.055

    # 4. Sharpness & lighting on face region
    x0 = int(np.clip(xmin * w, 0, w - 2))
    y0 = int(np.clip(ymin * h, 0, h - 2))
    x1 = int(np.clip(xmax * w, x0 + 2, w))
    y1 = int(np.clip(ymax * h, y0 + 2, h))
    face_gray = gray[y0:y1, x0:x1]
    blur_var = float(cv2.Laplacian(face_gray, cv2.CV_64F).var())
    brightness = float(np.mean(face_gray))
    sharp_ok = blur_var >= 26.0
    light_ok = 46.0 <= brightness <= 235.0
    quality_ok = sharp_ok and light_ok

    # 5. Stillness
    cur_vec = np.array(
        [[r_eye.x, r_eye.y], [l_eye.x, l_eye.y], [nose.x, nose.y], [mouth.x, mouth.y]],
        dtype=np.float32,
    )
    prev_vec = _PREV_FACE_PTS.get(session_id)
    if prev_vec is not None and prev_vec.shape == cur_vec.shape:
        motion = float(np.mean(np.linalg.norm(cur_vec - prev_vec, axis=1)))
    else:
        motion = 0.04
    _PREV_FACE_PTS[session_id] = cur_vec
    still_ok = motion <= 0.014

    checks = {
        "full_body": framing_ok,
        "facing": angle_ok,
        "pose": level_ok,
        "quality": quality_ok,
        "stillness": still_ok,
    }
    score = int(round(100 * sum(checks.values()) / len(checks)))
    ready = all(checks.values())

    if not good_size:
        guidance = "Move closer so your face fills the ring" if fh < 0.28 else "Move slightly back"
    elif not centered:
        guidance = "Center your face inside the ring"
    elif not angle_ok:
        if target_angle == "center":
            guidance = "Look straight ahead into the camera"
        elif target_angle == "left":
            guidance = "Slowly turn your head LEFT (show right cheek & ear)"
        elif target_angle == "right":
            guidance = "Slowly turn your head RIGHT (show left cheek & ear)"
        elif target_angle == "up":
            guidance = "Tilt your chin slightly UP"
        else:
            guidance = "Look straight ahead"
    elif not level_ok:
        guidance = "Keep your head level"
    elif not light_ok:
        guidance = "Face a light source for clearer detail" if brightness < 46 else "Reduce harsh glare"
    elif not sharp_ok:
        guidance = "Hold steady so camera focuses"
    elif not still_ok:
        guidance = "Hold still..."
    else:
        guidance = f"Locked ({target_angle})! Capturing..."

    return {
        "detected": True,
        "ready": ready,
        "score": score,
        "angle": target_angle,
        "yaw": round(yaw, 3),
        "pitch": round(pitch, 3),
        "guidance": guidance,
        "checks": checks,
        "metrics": {
            "sharpness": round(blur_var, 1),
            "brightness": round(brightness, 1),
            "motion": round(motion, 4),
        },
        "keypoints": [
            {"x": round(float(r_eye.x), 4), "y": round(float(r_eye.y), 4)},
            {"x": round(float(l_eye.x), 4), "y": round(float(l_eye.y), 4)},
            {"x": round(float(nose.x), 4), "y": round(float(nose.y), 4)},
            {"x": round(float(mouth.x), 4), "y": round(float(mouth.y), 4)},
            {"x": round(float(r_cheek.x), 4), "y": round(float(r_cheek.y), 4)},
            {"x": round(float(l_cheek.x), 4), "y": round(float(l_cheek.y), 4)},
        ],
    }


def pick_sharpest_frame(frames_bytes: list[bytes]) -> tuple[bytes, float]:
    """Score a burst of raw image frames by Laplacian focus sharpness and return the crispest one."""
    best_bytes = frames_bytes[0]
    best_score = -1.0
    for raw in frames_bytes:
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        # Focus metric on the central person region (ignore outer background blur)
        h, w = gray.shape
        crop = gray[int(h * 0.05) : int(h * 0.95), int(w * 0.18) : int(w * 0.82)]
        score = float(cv2.Laplacian(crop, cv2.CV_64F).var())
        if score > best_score:
            best_score = score
            best_bytes = raw
    return best_bytes, max(0.0, best_score)


def analyze_camera_frame(
    bgr_frame: np.ndarray,
    target_side: str = "front",
    session_id: str = "default",
) -> dict:
    """Analyze a webcam frame for body framing, front/back orientation, A-pose, sharpness, and stillness."""
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    pose = _get_pose_detector()
    res = pose.process(rgb)

    # 1. Image quality (sharpness & lighting)
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    sharp_ok = blur_var >= 28.0
    light_ok = 42.0 <= brightness <= 230.0
    quality_ok = sharp_ok and light_ok

    if not res.pose_landmarks:
        _PREV_LANDMARKS.pop(session_id, None)
        return {
            "detected": False,
            "ready": False,
            "score": 0,
            "guidance": "Step into frame so your full body is visible",
            "checks": {
                "full_body": False,
                "facing": False,
                "pose": False,
                "quality": quality_ok,
                "stillness": False,
            },
            "metrics": {
                "sharpness": round(blur_var, 1),
                "brightness": round(brightness, 1),
                "motion": 1.0,
            },
            "landmarks": {},
            "edges": SKELETON_EDGES,
        }

    lms = res.pose_landmarks.landmark

    def pt(idx: int):
        lm = lms[idx]
        return float(lm.x), float(lm.y), float(lm.visibility)

    nose_x, nose_y, nose_v = pt(NOSE)
    ls_x, ls_y, ls_v = pt(L_SHOULDER)
    rs_x, rs_y, rs_v = pt(R_SHOULDER)
    lw_x, lw_y, lw_v = pt(L_WRIST)
    rw_x, rw_y, rw_v = pt(R_WRIST)
    lh_x, lh_y, lh_v = pt(L_HIP)
    rh_x, rh_y, rh_v = pt(R_HIP)
    la_x, la_y, la_v = pt(L_ANKLE)
    ra_x, ra_y, ra_v = pt(R_ANKLE)

    # 2. Full-body framing check
    # Long/dark pants and back-facing views lower MediaPipe's ankle visibility score even when ankles
    # are cleanly tracked in frame — use a gentler ankle threshold (0.15) while keeping torso at 0.35.
    torso_vis = min(ls_v, rs_v, lh_v, rh_v)
    ankle_vis = min(la_v, ra_v)
    ankles_in_frame = (ankle_vis >= 0.15) and (max(la_y, ra_y) <= 0.97)
    all_visible = (torso_vis >= 0.35) and ankles_in_frame
    top_y = min(nose_y - 0.06, ls_y - 0.14)
    bot_y = max(la_y, ra_y) + 0.03
    body_h = bot_y - top_y
    center_x = (ls_x + rs_x + lh_x + rh_x) * 0.25

    in_bounds = (
        top_y >= 0.01
        and bot_y <= 0.99
        and min(ls_x, rs_x, lw_x, rw_x) >= 0.02
        and max(ls_x, rs_x, lw_x, rw_x) <= 0.98
    )
    good_distance = 0.46 <= body_h <= 0.94
    centered = 0.35 <= center_x <= 0.65
    full_body_ok = all_visible and in_bounds and good_distance and centered

    # 3. Front vs Back orientation check (on raw unmirrored camera frame)
    # Facing camera (front): anatomical LEFT shoulder is on the RIGHT side of image (ls_x > rs_x)
    # Back to camera (back): anatomical LEFT shoulder is on the LEFT side of image (ls_x < rs_x)
    # Compute shoulder/height ratio in TRUE PIXEL space so 16:9 widescreen webcams don't shrink
    # narrow/female shoulders below the sideways threshold!
    shoulder_dx = ls_x - rs_x
    shoulder_span_px = abs(shoulder_dx) * float(w)
    body_h_px = max(body_h * float(h), 1.0)
    not_sideways = (shoulder_span_px / body_h_px) >= 0.12
    is_front_facing = shoulder_dx > 0.0
    facing_ok = not_sideways and (
        is_front_facing if target_side == "front" else (not is_front_facing)
    )

    # 4. Accurate A-Pose check:
    #    - Level shoulders & hips
    #    - Arms straight & angled cleanly away from torso (8..46 true degrees) so arms never overlap torso shirt!
    #    - Wrists below elbows
    le_x, le_y, _ = pt(L_ELBOW)
    re_x, re_y, _ = pt(R_ELBOW)
    shoulders_level = abs(ls_y - rs_y) <= 0.055
    hips_level = abs(lh_y - rh_y) <= 0.06
    arms_down = (lw_y > le_y + 0.025) and (rw_y > re_y + 0.025) and (le_y > ls_y + 0.025) and (re_y > rs_y + 0.025)

    # Measure TRUE geometric arm abduction angle in pixel space (aspect-ratio independent!)
    def arm_angle_deg(sx, sy, wx, wy):
        dx = abs(wx - sx) * float(w)
        dy = max((wy - sy) * float(h), 1e-4)
        return math.degrees(math.atan2(dx, dy))

    l_ang = arm_angle_deg(ls_x, ls_y, lw_x, lw_y)
    r_ang = arm_angle_deg(rs_x, rs_y, rw_x, rw_y)
    arms_too_close = (l_ang < 8.0) or (r_ang < 8.0)
    arms_too_wide = (l_ang > 46.0) or (r_ang > 46.0)
    arms_apose = arms_down and (not arms_too_close) and (not arms_too_wide)
    pose_ok = shoulders_level and hips_level and arms_apose

    # 5. Stillness check (average motion of torso + wrists + ankles across frames)
    cur_vec = np.array([[lms[i].x, lms[i].y] for i in KEY_INDICES], dtype=np.float32)
    prev_vec = _PREV_LANDMARKS.get(session_id)
    if prev_vec is not None and prev_vec.shape == cur_vec.shape:
        motion = float(np.mean(np.linalg.norm(cur_vec - prev_vec, axis=1)))
    else:
        motion = 0.05
    _PREV_LANDMARKS[session_id] = cur_vec
    still_ok = motion <= 0.014

    checks = {
        "full_body": full_body_ok,
        "facing": facing_ok,
        "pose": pose_ok,
        "quality": quality_ok,
        "stillness": still_ok,
    }
    score = int(round(100 * sum(checks.values()) / len(checks)))
    ready = all(checks.values())

    # Priority-ordered coaching guidance
    if not all_visible or not in_bounds:
        if bot_y > 0.98 or not ankles_in_frame:
            guidance = "Step back so your feet are in frame"
        elif top_y < 0.02:
            guidance = "Step back so your full head is visible"
        else:
            guidance = "Step back to fit your full body in the outline"
    elif not good_distance:
        guidance = "Step closer to fill the rig outline" if body_h < 0.52 else "Step back slightly"
    elif not centered:
        guidance = "Move right to center" if center_x < 0.36 else "Move left to center"
    elif not facing_ok:
        if not not_sideways:
            guidance = "Square your shoulders to the camera"
        elif target_side == "front":
            guidance = "Face the camera for your front photo"
        else:
            guidance = "Turn around so your back faces the camera"
    elif not pose_ok:
        if not arms_down or arms_too_wide:
            guidance = "Lower your arms slightly into a relaxed A-pose"
        elif arms_too_close:
            guidance = "Hold arms slightly away from your sides (A-pose)"
        else:
            guidance = "Keep shoulders and hips level"
    elif not light_ok:
        guidance = "Add a little more light" if brightness < 42 else "Reduce harsh backlight"
    elif not sharp_ok:
        guidance = "Camera is blurry — hold steady"
    elif not still_ok:
        guidance = "Hold still..."
    else:
        guidance = "Locked on! Holding steady to capture..."

    landmark_map = {
        str(i): {"x": round(float(lms[i].x), 4), "y": round(float(lms[i].y), 4), "v": round(float(lms[i].visibility), 2)}
        for i in KEY_INDICES
    }

    return {
        "detected": True,
        "ready": ready,
        "score": score,
        "guidance": guidance,
        "checks": checks,
        "metrics": {
            "sharpness": round(blur_var, 1),
            "brightness": round(brightness, 1),
            "motion": round(motion, 4),
        },
        "landmarks": landmark_map,
        "edges": SKELETON_EDGES,
    }
