"""Persistent local disk gallery for saving, reloading, editing, and organizing Male/Female PSX scans."""

from __future__ import annotations

import base64
import io
import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
GALLERY_DIR = ROOT_DIR / "gallery"


def _ensure_dir():
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)


def _save_rgba(path: Path, rgba: np.ndarray):
    Image.fromarray(rgba, mode="RGBA").save(path, format="PNG", optimize=True)


def _load_rgba(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    return np.asarray(Image.open(path).convert("RGBA"), dtype=np.uint8)


def _safe_id(scan_id: str) -> str:
    cleaned = "".join(c for c in scan_id if c.isalnum() or c in ("-", "_"))
    if not cleaned:
        raise ValueError("Invalid scan_id")
    return cleaned


def list_scans(gender: str | None = None) -> list[dict]:
    _ensure_dir()
    items: list[dict] = []
    for folder in GALLERY_DIR.iterdir():
        if not folder.is_dir():
            continue
        meta_path = folder / "meta.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if gender in ("male", "female") and meta.get("gender") != gender:
            continue
        meta["thumb_url"] = f"/api/gallery/{meta['id']}/thumb?t={int(meta.get('updated_at', 0))}"
        items.append(meta)
    items.sort(key=lambda m: m.get("updated_at", m.get("created_at", 0)), reverse=True)
    return items


def save_scan(
    *,
    name: str,
    gender: str,
    rig_id: str,
    front_rgba: np.ndarray | None,
    back_rgba: np.ndarray | None,
    face_rgba: np.ndarray | None,
    face_views_rgba: dict[str, np.ndarray],
    front_align: dict,
    back_align: dict,
    style: dict,
    hair_style: str,
    hair_settings: dict | None = None,
    thumb_data_url: str | None = None,
    baked_png_bytes: bytes | None = None,
    scan_id: str | None = None,
) -> dict:
    _ensure_dir()
    now = time.time()
    sid = _safe_id(scan_id) if scan_id else f"scan_{uuid.uuid4().hex[:10]}"
    folder = GALLERY_DIR / sid
    folder.mkdir(parents=True, exist_ok=True)

    meta_path = folder / "meta.json"
    created_at = now
    if meta_path.exists():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            created_at = float(old.get("created_at", now))
        except Exception:
            pass

    # An update replaces the complete set of captures.
    captures = {"front": front_rgba, "back": back_rgba, "face": face_rgba}
    for angle in ("center", "left", "right", "up"):
        captures[f"face_{angle}"] = face_views_rgba.get(angle)
    for key, arr in captures.items():
        if arr is not None:
            _save_rgba(folder / f"{key}.png", arr)
    for key, arr in captures.items():
        if arr is None:
            (folder / f"{key}.png").unlink(missing_ok=True)

    if baked_png_bytes:
        (folder / "baked_tex.png").write_bytes(baked_png_bytes)

    else:
        (folder / "baked_tex.png").unlink(missing_ok=True)

    if thumb_data_url:
        b64 = thumb_data_url.split(",", 1)[1] if "," in thumb_data_url else thumb_data_url
        try:
            thumb_im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
            thumb_im.thumbnail((360, 360), Image.Resampling.NEAREST)
            thumb_im.save(folder / "thumb.png", format="PNG", optimize=True)
        except Exception:
            (folder / "thumb.png").unlink(missing_ok=True)
    else:
        (folder / "thumb.png").unlink(missing_ok=True)

    meta: dict[str, Any] = {
        "id": sid,
        "name": (name or "Untitled Scan").strip()[:60] or "Untitled Scan",
        "gender": "female" if gender == "female" else "male",
        "rig_id": rig_id,
        "created_at": created_at,
        "updated_at": now,
        "has_front": (folder / "front.png").exists(),
        "has_back": (folder / "back.png").exists(),
        "has_face": (folder / "face.png").exists(),
        "face_angles": [a for a in ("center", "left", "right", "up") if (folder / f"face_{a}.png").exists()],
        "front_align": front_align,
        "back_align": back_align,
        "style": style,
        "hair_style": hair_style,
        "hair_settings": hair_settings,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["thumb_url"] = f"/api/gallery/{sid}/thumb?t={int(now)}"
    return meta


def load_scan_assets(scan_id: str) -> tuple[dict, dict[str, np.ndarray | None], dict[str, np.ndarray]] | None:
    sid = _safe_id(scan_id)
    folder = GALLERY_DIR / sid
    meta_path = folder / "meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    photos = {
        "front": _load_rgba(folder / "front.png"),
        "back": _load_rgba(folder / "back.png"),
        "face": _load_rgba(folder / "face.png"),
    }
    face_views: dict[str, np.ndarray] = {}
    for angle in ("center", "left", "right", "up"):
        arr = _load_rgba(folder / f"face_{angle}.png")
        if arr is not None:
            face_views[angle] = arr
    return meta, photos, face_views


def get_thumb_bytes(scan_id: str) -> bytes | None:
    sid = _safe_id(scan_id)
    folder = GALLERY_DIR / sid
    for candidate in ("thumb.png", "baked_tex.png", "front.png", "back.png"):
        p = folder / candidate
        if p.exists():
            return p.read_bytes()
    return None


def update_scan_meta(scan_id: str, name: str | None = None, gender: str | None = None) -> dict | None:
    sid = _safe_id(scan_id)
    meta_path = GALLERY_DIR / sid / "meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if name is not None and name.strip():
        meta["name"] = name.strip()[:60]
    if gender in ("male", "female"):
        meta["gender"] = gender
    meta["updated_at"] = time.time()
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["thumb_url"] = f"/api/gallery/{sid}/thumb?t={int(meta['updated_at'])}"
    return meta


def delete_scan(scan_id: str) -> bool:
    sid = _safe_id(scan_id)
    folder = GALLERY_DIR / sid
    if not folder.exists() or not folder.is_dir():
        return False
    shutil.rmtree(folder)
    return True
