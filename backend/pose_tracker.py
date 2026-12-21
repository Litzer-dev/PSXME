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


def _get_face_detector():
    global _FACE_DETECTOR
    if _FACE_DETECTOR is None:
        _FACE_DETECTOR = mp.solutions.face_detection.FaceDetection(
            model_selection=0,  # Short-range high-accuracy webcam face model
            min_detection_confidence=0.55,
        )
    return _FACE_DETECTOR


def analyze_face_frame(bgr_frame: np.ndarray, session_id: str = "default") -> dict:
    """Analyze a close-up webcam frame for AI Face Capture (framing, straight gaze, level head, sharpness, stillness)."""
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    det = _get_face_detector()
    res = det.process(rgb)

    if not res.detections:
        _PREV_FACE_PTS.pop(session_id, None)
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(np.mean(gray))
        return {
            "detected": False,
            "ready": False,
            "score": 0,
            "guidance": "Step close so your face fills the oval guide",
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
            "face_box": None,
            "keypoints": [],
        }

    d = res.detections[0]
    box = d.location_data.relative_bounding_box
    kps = d.location_data.relative_keypoints
    # MediaPipe FaceDetection keypoints: 0=right_eye, 1=left_eye, 2=nose_tip, 3=mouth_center, 4=right_ear, 5=left_ear
    re = (float(kps[0].x), float(kps[0].y))
    le = (float(kps[1].x), float(kps[1].y))
    nose = (float(kps[2].x), float(kps[2].y))
    mouth = (float(kps[3].x), float(kps[3].y))

    cx = float(box.xmin + box.width * 0.5)
    cy = float(box.ymin + box.height * 0.5)
    fh = float(box.height)
    fw = float(box.width)

    # 1. Framing (close-up size & centered)
    good_size = 0.28 <= fh <= 0.78
    centered = (0.34 <= cx <= 0.66) and (0.24 <= cy <= 0.72)
    framing_ok = good_size and centered

    # 2. Straight-ahead gaze (nose horizontally centered between eyes)
    eye_dx = max(abs(le[0] - re[0]), 1e-4)
    min_eye_x = min(le[0], re[0])
    nose_ratio = (nose[0] - min_eye_x) / eye_dx
    facing_ok = 0.32 <= nose_ratio <= 0.68

    # 3. Level head (eyes horizontal)
    level_ok = abs(le[1] - re[1]) <= 0.045

    # 4. Sharpness & lighting on the face region
    x0 = int(np.clip(box.xmin * w, 0, w - 2))
    y0 = int(np.clip(box.ymin * h, 0, h - 2))
    x1 = int(np.clip((box.xmin + box.width) * w, x0 + 2, w))
    y1 = int(np.clip((box.ymin + box.height) * h, y0 + 2, h))
    face_gray = gray[y0:y1, x0:x1]
    blur_var = float(cv2.Laplacian(face_gray, cv2.CV_64F).var())
    brightness = float(np.mean(face_gray))
    sharp_ok = blur_var >= 28.0
    light_ok = 48.0 <= brightness <= 232.0
    quality_ok = sharp_ok and light_ok

    # 5. Stillness
    cur_vec = np.array([re, le, nose, mouth], dtype=np.float32)
    prev_vec = _PREV_FACE_PTS.get(session_id)
    if prev_vec is not None and prev_vec.shape == cur_vec.shape:
        motion = float(np.mean(np.linalg.norm(cur_vec - prev_vec, axis=1)))
    else:
        motion = 0.04
    _PREV_FACE_PTS[session_id] = cur_vec
    still_ok = motion <= 0.012

    checks = {
        "full_body": framing_ok,
        "facing": facing_ok,
        "pose": level_ok,
        "quality": quality_ok,
        "stillness": still_ok,
    }
    score = int(round(100 * sum(checks.values()) / len(checks)))
    ready = all(checks.values())

    if not good_size:
        guidance = "Move closer so your face fills the oval" if fh < 0.28 else "Move slightly back from camera"
    elif not centered:
        guidance = "Center your face inside the oval guide"
    elif not facing_ok:
        guidance = "Look straight ahead into the camera"
    elif not level_ok:
        guidance = "Keep your head level"
    elif not light_ok:
        guidance = "Face a light source for clearer detail" if brightness < 48 else "Reduce harsh glare on face"
    elif not sharp_ok:
        guidance = "Hold steady so camera focuses"
    elif not still_ok:
        guidance = "Hold still..."
    else:
        guidance = "Perfect face lock! Capturing..."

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
        "face_box": {
            "x": round(float(box.xmin), 4),
            "y": round(float(box.ymin), 4),
            "w": round(fw, 4),
            "h": round(fh, 4),
        },
        "keypoints": [
            {"x": round(re[0], 4), "y": round(re[1], 4)},
            {"x": round(le[0], 4), "y": round(le[1], 4)},
            {"x": round(nose[0], 4), "y": round(nose[1], 4)},
            {"x": round(mouth[0], 4), "y": round(mouth[1], 4)},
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
    required_vis = [ls_v, rs_v, lh_v, rh_v, la_v, ra_v]
    all_visible = min(required_vis) >= 0.42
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
    good_distance = 0.52 <= body_h <= 0.94
    centered = 0.36 <= center_x <= 0.64
    full_body_ok = all_visible and in_bounds and good_distance and centered

    # 3. Front vs Back orientation check (on raw unmirrored camera frame)
    # Facing camera (front): anatomical LEFT shoulder is on the RIGHT side of image (ls_x > rs_x)
    # Back to camera (back): anatomical LEFT shoulder is on the LEFT side of image (ls_x < rs_x)
    shoulder_dx = ls_x - rs_x
    shoulder_span = abs(shoulder_dx)
    not_sideways = (shoulder_span / max(body_h, 0.1)) >= 0.12
    is_front_facing = shoulder_dx > 0.0
    facing_ok = not_sideways and (
        is_front_facing if target_side == "front" else (not is_front_facing)
    )

    # 4. Relaxed A-pose check (level shoulders, arms down & not raised above shoulders)
    shoulders_level = abs(ls_y - rs_y) <= 0.065
    arms_down = (lw_y > ls_y + 0.05) and (rw_y > rs_y + 0.05)
    pose_ok = shoulders_level and arms_down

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
        if bot_y > 0.98 or min(la_v, ra_v) < 0.42:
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
        guidance = "Keep shoulders level and arms slightly out in an A-pose"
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
