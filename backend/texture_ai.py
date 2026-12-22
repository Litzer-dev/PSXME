"""Optional local ONNX texture passes. Inputs and results stay in memory."""
from hashlib import blake2b
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import onnxruntime as ort

_FOLDER = Path(__file__).resolve().parent.parent / "models"
_FILES = {"face": "gfpgan_1.4.onnx", "repair": "lama_fp32.onnx"}
_sessions = {}
_cache = {}
_lock = Lock()


def available():
    return {key: (_FOLDER / filename).is_file() for key, filename in _FILES.items()}


def _predict(kind, image, mask=None):
    # Cache only the most recent crops so style adjustments don't repeat inference.
    digest = blake2b(image.tobytes(), digest_size=16)
    if mask is not None:
        digest.update(mask.tobytes())
    key = (kind, digest.digest())
    with _lock:
        if key in _cache:
            return _cache[key]
        if kind not in _sessions:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.log_severity_level = 3
            _sessions[kind] = ort.InferenceSession(
                str(_FOLDER / _FILES[kind]), opts, providers=["CPUExecutionProvider"])
        tensor = image.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        if kind == "face":
            feed = {"input": tensor * 2 - 1}
        else:
            feed = {"image": tensor, "mask": (mask[None, None] > 0).astype(np.float32)}
        result = _sessions[kind].run(["output"], feed)[0][0].transpose(1, 2, 0)
        if kind == "face":
            result = (result + 1) * 127.5
        if not np.isfinite(result).all():
            raise ValueError("Invalid model output")
        output = np.clip(result, 0, 255).astype(np.uint8)
        if len(_cache) >= 6:
            _cache.pop(next(iter(_cache)))
        _cache[key] = output
        return output


def restore_face(crop, strength):
    """Map the aligned PSXME eye line to GFPGAN's square portrait framing."""
    h, w = crop.shape[:2]
    rgb = crop[:, :, :3]
    transform = np.float32([[360 / w, 0, 76], [0, 436 / h, 57]])
    square = cv2.warpAffine(rgb, transform, (512, 512), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REFLECT_101)
    restored = _predict("face", square)
    detail = cv2.warpAffine(restored, transform, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_AREA)
    # Retain low-frequency original skin color and feather away from the central face.
    delta = detail.astype(np.float32) - rgb
    delta -= cv2.GaussianBlur(delta, (0, 0), max(w / 18, 1))
    y, x = np.ogrid[:h, :w]
    radius = ((x / w - .5) / .39) ** 2 + ((y / h - .52) / .36) ** 2
    weight = np.clip((1 - radius) * 3, 0, 1) * np.clip(strength, 0, 1)
    out = crop.copy()
    out[:, :, :3] = np.clip(rgb + delta * weight[:, :, None], 0, 255).astype(np.uint8)
    return out


def inpaint(rgb, mask):
    """Use a padded square around the damage and copy only masked pixels back."""
    x, y, w, h = cv2.boundingRect(mask)
    if not w or not h:
        return rgb
    size = max(160, int(max(w, h) * 1.35))
    x0, y0 = x + (w - size) // 2, y + (h - size) // 2
    scale = 512 / size
    transform = np.float32([[scale, 0, -x0 * scale], [0, scale, -y0 * scale]])
    square = cv2.warpAffine(rgb, transform, (512, 512), borderMode=cv2.BORDER_REFLECT_101)
    holes = cv2.warpAffine(mask, transform, (512, 512), flags=cv2.INTER_NEAREST)
    holes = cv2.dilate(holes, np.ones((3, 3), np.uint8))
    prediction = _predict("repair", square, holes)
    restored = cv2.warpAffine(prediction, transform, (rgb.shape[1], rgb.shape[0]),
                              flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    out = rgb.copy()
    out[mask > 0] = restored[mask > 0]
    return out
