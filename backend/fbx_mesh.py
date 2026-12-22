"""FBX binary parser and UV-to-3D lookup table generator for male_casual.fbx."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


# Orthographic projection bounds for the 3D rig (isotropic 1:2 aspect ratio)
# Rig bounds: X in [-0.336, +0.336], Y in [0.0006, 1.7263]
PROJ_X_MIN = -0.48
PROJ_X_MAX = 0.48
PROJ_Y_MIN = -0.08
PROJ_Y_MAX = 1.84
CANVAS_W = 768
CANVAS_H = 1536
UV_SIZE = 256


@dataclass
class RigMeshData:
    vertices: np.ndarray          # (V, 3) float32
    vertex_normals: np.ndarray    # (V, 3) float32
    triangles: np.ndarray         # (T, 3) int32 vertex indices
    tri_uvs: np.ndarray           # (T, 3, 2) float32 UV coordinates
    pos_map: np.ndarray           # (UV_SIZE, UV_SIZE, 3) float32
    norm_map: np.ndarray          # (UV_SIZE, UV_SIZE, 3) float32
    uv_mask: np.ndarray           # (UV_SIZE, UV_SIZE) bool
    front_silhouette: np.ndarray  # (CANVAS_H, CANVAS_W, 4) uint8 RGBA
    back_silhouette: np.ndarray   # (CANVAS_H, CANVAS_W, 4) uint8 RGBA
    rig_bounds: dict              # Normalized rig Y/X bounds in canvas space


def _read_prop(data: bytes, p: int):
    t = chr(data[p])
    p += 1
    if t == "Y":
        return struct.unpack_from("<h", data, p)[0], p + 2
    if t == "C":
        return data[p], p + 1
    if t == "I":
        return struct.unpack_from("<i", data, p)[0], p + 4
    if t == "F":
        return struct.unpack_from("<f", data, p)[0], p + 4
    if t == "D":
        return struct.unpack_from("<d", data, p)[0], p + 8
    if t == "L":
        return struct.unpack_from("<q", data, p)[0], p + 8
    if t in ("S", "R"):
        length = struct.unpack_from("<I", data, p)[0]
        p += 4
        val = data[p : p + length]
        if t == "S":
            val = val.decode("utf-8", "replace")
        return val, p + length
    if t in ("f", "d", "i", "l", "b", "c"):
        arr_len, enc, comp_len = struct.unpack_from("<III", data, p)
        p += 12
        raw = data[p : p + comp_len]
        p += comp_len
        if enc == 1:
            raw = zlib.decompress(raw)
        return (t, arr_len, raw), p
    raise ValueError(f"Unsupported FBX property type {t!r} at offset {p}")


def _read_node(data: bytes, p: int):
    end_off, num_props, _prop_len, name_len = struct.unpack_from("<IIIB", data, p)
    p += 13
    if end_off == 0:
        return None, p
    name = data[p : p + name_len].decode("utf-8", "replace")
    p += name_len
    props = []
    for _ in range(num_props):
        v, p = _read_prop(data, p)
        props.append(v)
    children = []
    while p < end_off:
        child, p = _read_node(data, p)
        if child is None:
            break
        children.append(child)
    return (name, props, children), end_off


def _apply_pack_apose(
    verts: np.ndarray,
    arm_l_indices: set[int] | None = None,
    arm_r_indices: set[int] | None = None,
    angle_deg: float = 24.0,
) -> np.ndarray:
    """Articulate pack arm vertices outward by +/-24 deg around shoulder pivots into a true A-pose.

    Uses exact FBX Skin Cluster vertex indices (UpperArm/LowerArm/Hand L & R) so hips, coats,
    and dresses are NEVER touched.
    """
    out = verts.copy()
    rad = np.deg2rad(angle_deg)
    piv_x, piv_y = 0.165, 1.415

    for sign, idx_set in ((1.0, arm_l_indices), (-1.0, arm_r_indices)):
        if not idx_set:
            continue
        idxs = np.array(sorted(i for i in idx_set if 0 <= i < len(out)), dtype=np.int32)
        if len(idxs) == 0:
            continue
        dx = out[idxs, 0] - sign * piv_x
        dy = out[idxs, 1] - piv_y
        ang = rad * sign
        ca = float(np.cos(ang))
        sa = float(np.sin(ang))
        out[idxs, 0] = sign * piv_x + dx * ca - dy * sa
        out[idxs, 1] = piv_y + dx * sa + dy * ca
    return out


def _parse_fbx_geometry(
    fbx_path: Path,
    geometry_name: str | None = None,
    rotate_x_neg90: bool = False,
    normalize_height: float | None = None,
):
    data = fbx_path.read_bytes()
    if not data.startswith(b"Kaydara FBX Binary"):
        raise ValueError(f"{fbx_path} is not a binary FBX file")

    pos = 27
    nodes = []
    while pos < len(data) - 13:
        node, pos = _read_node(data, pos)
        if node is None:
            break
        nodes.append(node)

    verts = None
    pvi = None
    uvs = None
    uv_idx = None
    target_geom_oid = None
    objs_by_id: dict[int, tuple] = {}
    children_of: dict[int, list[int]] = {}

    for name, _props, children in nodes:
        if name == "Objects":
            for cname, cprops, cch in children:
                oid = cprops[0] if cprops else None
                g_label = cprops[1].split("\x00")[0] if len(cprops) > 1 and isinstance(cprops[1], str) else ""
                if oid is not None:
                    objs_by_id[oid] = (cname, g_label, cprops[2] if len(cprops) > 2 else "", cch)
                if cname != "Geometry" or verts is not None:
                    continue
                if geometry_name is not None and g_label != geometry_name:
                    continue
                target_geom_oid = oid
                for gname, gprops, gch in cch:
                    if gname == "Vertices":
                        t, _, raw = gprops[0]
                        dtype = "<f8" if t == "d" else "<f4"
                        verts = np.frombuffer(raw, dtype=dtype).reshape(-1, 3).astype(np.float32)
                    elif gname == "PolygonVertexIndex":
                        _, _, raw = gprops[0]
                        pvi = np.frombuffer(raw, dtype="<i4")
                    elif gname == "LayerElementUV":
                        for uvn, uvp, _ in gch:
                            if uvn == "UV":
                                t, _, raw = uvp[0]
                                dtype = "<f8" if t == "d" else "<f4"
                                uvs = np.frombuffer(raw, dtype=dtype).reshape(-1, 2).astype(np.float32)
                            elif uvn == "UVIndex":
                                _, _, raw = uvp[0]
                                uv_idx = np.frombuffer(raw, dtype="<i4")
        elif name == "Connections":
            for _cn, cp, _cc in children:
                if len(cp) >= 3:
                    children_of.setdefault(cp[2], []).append(cp[1])

    if verts is None or pvi is None or uvs is None:
        raise ValueError(f"Failed to extract mesh vertices/UVs ({geometry_name}) from {fbx_path}")

    # Extract exact left/right arm vertex indices from FBX Skin Cluster deformers
    arm_l_indices: set[int] = set()
    arm_r_indices: set[int] = set()
    if target_geom_oid is not None:
        for sk_id in children_of.get(target_geom_oid, []):
            sk = objs_by_id.get(sk_id)
            if not sk or sk[0] != "Deformer" or sk[2] != "Skin":
                continue
            for cl_id in children_of.get(sk_id, []):
                cl = objs_by_id.get(cl_id)
                if not cl or cl[0] != "Deformer" or cl[2] != "Cluster":
                    continue
                bname = ""
                for b_id in children_of.get(cl_id, []):
                    b = objs_by_id.get(b_id)
                    if b and b[0] == "Model":
                        bname = b[1]
                        break
                is_l = any(k in bname for k in ("UpperArm.L", "LowerArm.L", "Hand.L"))
                is_r = any(k in bname for k in ("UpperArm.R", "LowerArm.R", "Hand.R"))
                if not (is_l or is_r):
                    continue
                for gn, gp, _ in cl[3]:
                    if gn == "Indexes":
                        idxs = np.frombuffer(gp[0][2], dtype="<i4").tolist()
                        if is_l:
                            arm_l_indices.update(idxs)
                        else:
                            arm_r_indices.update(idxs)

    # Convert Blender Z-up (-90 deg X local rotation) to canonical Y-up, +Z-front coordinates
    if rotate_x_neg90:
        verts = np.stack([verts[:, 0], verts[:, 2], -verts[:, 1]], axis=-1).astype(np.float32)

    # Normalize to canonical standing height (feet at Y=0, X/Z centered)
    if normalize_height is not None:
        vmin = verts.min(axis=0)
        vmax = verts.max(axis=0)
        h = float(vmax[1] - vmin[1])
        scale = normalize_height / h if h > 1e-4 else 1.0
        cx = 0.5 * (vmin[0] + vmax[0])
        cz = 0.5 * (vmin[2] + vmax[2])
        verts = np.stack(
            [(verts[:, 0] - cx) * scale, (verts[:, 1] - vmin[1]) * scale, (verts[:, 2] - cz) * scale],
            axis=-1,
        ).astype(np.float32)

    # Put Male/Female pack rigs into a clean 24-deg A-pose using exact FBX skin cluster arm vertices
    if rotate_x_neg90:
        verts = _apply_pack_apose(verts, arm_l_indices=arm_l_indices, arm_r_indices=arm_r_indices, angle_deg=24.0)

    # Fan-triangulate polygons and track per-corner UV indices
    tris = []
    tri_uvs = []
    poly_v = []
    poly_uv = []
    for corner_i, raw_vi in enumerate(pvi):
        is_end = raw_vi < 0
        vi = ~raw_vi if is_end else int(raw_vi)
        ui = int(uv_idx[corner_i]) if uv_idx is not None else corner_i
        poly_v.append(vi)
        poly_uv.append(uvs[ui])
        if is_end:
            for k in range(1, len(poly_v) - 1):
                tris.append([poly_v[0], poly_v[k], poly_v[k + 1]])
                tri_uvs.append([poly_uv[0], poly_uv[k], poly_uv[k + 1]])
            poly_v = []
            poly_uv = []

    triangles = np.asarray(tris, dtype=np.int32)
    tri_uvs_arr = np.asarray(tri_uvs, dtype=np.float32)

    # Compute smooth area-weighted vertex normals
    v0 = verts[triangles[:, 0]]
    v1 = verts[triangles[:, 1]]
    v2 = verts[triangles[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    v_normals = np.zeros_like(verts)
    np.add.at(v_normals, triangles[:, 0], face_normals)
    np.add.at(v_normals, triangles[:, 1], face_normals)
    np.add.at(v_normals, triangles[:, 2], face_normals)
    norms = np.linalg.norm(v_normals, axis=1, keepdims=True)
    v_normals = np.divide(v_normals, np.maximum(norms, 1e-8))

    return verts, v_normals, triangles, tri_uvs_arr


def _rasterize_uv_maps(
    verts: np.ndarray,
    v_normals: np.ndarray,
    triangles: np.ndarray,
    tri_uvs: np.ndarray,
    size: int = UV_SIZE,
):
    """Rasterize every mesh triangle into UV space to build 3D pos & normal lookup maps."""
    pos_map = np.zeros((size, size, 3), dtype=np.float32)
    norm_map = np.zeros((size, size, 3), dtype=np.float32)
    uv_mask = np.zeros((size, size), dtype=bool)

    for ti in range(len(triangles)):
        uv = tri_uvs[ti]
        # Convert UV (u right, v up) to image pixel coords (x right, y down)
        px = uv[:, 0] * (size - 1)
        py = (1.0 - uv[:, 1]) * (size - 1)

        min_x = max(0, int(np.floor(px.min())))
        max_x = min(size - 1, int(np.ceil(px.max())))
        min_y = max(0, int(np.floor(py.min())))
        max_y = min(size - 1, int(np.ceil(py.max())))
        if min_x > max_x or min_y > max_y:
            continue

        xs = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)

        x0, y0 = px[0], py[0]
        x1, y1 = px[1], py[1]
        x2, y2 = px[2], py[2]

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue

        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1

        eps = -1e-3
        inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
        if not np.any(inside):
            continue

        tri_v = verts[triangles[ti]]
        tri_n = v_normals[triangles[ti]]

        w0i = w0[inside][:, None]
        w1i = w1[inside][:, None]
        w2i = w2[inside][:, None]

        interp_p = w0i * tri_v[0] + w1i * tri_v[1] + w2i * tri_v[2]
        interp_n = w0i * tri_n[0] + w1i * tri_n[1] + w2i * tri_n[2]
        n_len = np.linalg.norm(interp_n, axis=1, keepdims=True)
        interp_n = np.divide(interp_n, np.maximum(n_len, 1e-8))

        yy, xx = np.where(inside)
        yy += min_y
        xx += min_x
        pos_map[yy, xx] = interp_p
        norm_map[yy, xx] = interp_n
        uv_mask[yy, xx] = True

    return pos_map, norm_map, uv_mask


def world_to_canvas(x: np.ndarray, y: np.ndarray, is_back: bool = False):
    """Map world (x, y) coordinates to orthographic canvas pixel coordinates."""
    wx = -x if is_back else x
    u = (wx - PROJ_X_MIN) / (PROJ_X_MAX - PROJ_X_MIN)
    v = 1.0 - (y - PROJ_Y_MIN) / (PROJ_Y_MAX - PROJ_Y_MIN)
    return u * (CANVAS_W - 1), v * (CANVAS_H - 1)


def _render_silhouette(verts: np.ndarray, triangles: np.ndarray, is_back: bool) -> np.ndarray:
    """Render an orthographic silhouette + crisp contour overlay of the 3D rig."""
    fill = np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint8)
    cx, cy = world_to_canvas(verts[:, 0], verts[:, 1], is_back=is_back)
    pts2d = np.stack([cx, cy], axis=-1)

    for tri in triangles:
        poly = np.round(pts2d[tri]).astype(np.int32)
        cv2.fillConvexPoly(fill, poly, 255)

    # Extract crisp outline using morphological gradient
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edge = cv2.morphologyEx(fill, cv2.MORPH_GRADIENT, kernel)

    rgba = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    # Subtle translucent mint-cyan fill + bright crisp outline for alignment guide
    rgba[fill > 0] = [156, 134, 255, 50]
    rgba[edge > 0] = [190, 174, 255, 220]

    # Add subtle horizontal alignment ticks (head top, chin, shoulders, hips, feet)
    guide_ys = [1.726, 1.46, 1.38, 0.90, 0.001]
    for gy in guide_ys:
        _, py = world_to_canvas(np.array([0.0]), np.array([gy]), is_back=is_back)
        iy = int(np.clip(round(float(py[0])), 1, CANVAS_H - 2))
        rgba[iy - 1 : iy + 2, 16:52] = [190, 174, 255, 150]
        rgba[iy - 1 : iy + 2, CANVAS_W - 52 : CANVAS_W - 16] = [190, 174, 255, 150]

    return rgba


def _build_front_back_atlas_uvs(verts: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Generate clean, non-overlapping 2-half Front/Back Atlas UVs with a dedicated High-Density Head Band.

    - Body zone (v in [0.02, 0.68]): Left half = Front body, Right half = Back body.
    - Head/Face zone (v in [0.71, 0.98]): Dedicated 3-4x higher texel-density islands for Front Face
      (u in [0.03, 0.47]) and Back Head (u in [0.53, 0.97]) — classic PS1 character texture layout so
      eyes, glasses, nose, mouth, and facial hair stay crisp and recognizable.
    """
    v0 = verts[triangles[:, 0]]
    v1 = verts[triangles[:, 1]]
    v2 = verts[triangles[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    is_front = fn[:, 2] >= 0.0  # (T,)

    tri_v = verts[triangles]  # (T, 3, 3)
    tri_cx = tri_v[:, :, 0].mean(axis=1)
    tri_cy = tri_v[:, :, 1].mean(axis=1)
    is_head = (tri_cy >= 1.47) & (np.abs(tri_cx) <= 0.115)  # (T,)

    wx = np.where(is_front[:, None], tri_v[:, :, 0], -tri_v[:, :, 0])
    wy = tri_v[:, :, 1]

    # Body UVs (v in [0.02, 0.68])
    bxn = np.clip((wx - PROJ_X_MIN) / (PROJ_X_MAX - PROJ_X_MIN), 0.0, 1.0)
    byn = np.clip((wy + 0.06) / 1.62, 0.0, 1.0)
    bu = np.where(is_front[:, None], 0.02 + bxn * 0.46, 0.52 + bxn * 0.46)
    bv = 0.02 + byn * 0.66

    # Dedicated High-Density Head/Face UVs (v in [0.71, 0.98])
    hxn = np.clip((wx + 0.115) / 0.230, 0.0, 1.0)
    hyn = np.clip((wy - 1.440) / 0.300, 0.0, 1.0)
    hu = np.where(is_front[:, None], 0.03 + hxn * 0.44, 0.53 + hxn * 0.44)
    hv = 0.71 + hyn * 0.27

    u = np.where(is_head[:, None], hu, bu)
    v = np.where(is_head[:, None], hv, bv)
    return np.stack([u, v], axis=-1).astype(np.float32)


def load_rig_mesh(
    fbx_path: str | Path,
    geometry_name: str | None = None,
    rotate_x_neg90: bool = False,
    normalize_height: float | None = 1.73,
) -> RigMeshData:
    fbx_path = Path(fbx_path)
    verts, v_normals, triangles, _orig_tri_uvs = _parse_fbx_geometry(
        fbx_path,
        geometry_name=geometry_name,
        rotate_x_neg90=rotate_x_neg90,
        normalize_height=normalize_height,
    )
    tri_uvs = _build_front_back_atlas_uvs(verts, triangles)
    pos_map, norm_map, uv_mask = _rasterize_uv_maps(verts, v_normals, triangles, tri_uvs, UV_SIZE)
    front_sil = _render_silhouette(verts, triangles, is_back=False)
    back_sil = _render_silhouette(verts, triangles, is_back=True)

    # Normalized rig bounding box in canvas space (0..1)
    x_min_px, y_top_px = world_to_canvas(np.array([verts[:, 0].min()]), np.array([verts[:, 1].max()]))
    x_max_px, y_bot_px = world_to_canvas(np.array([verts[:, 0].max()]), np.array([verts[:, 1].min()]))
    rig_bounds = {
        "canvas_w": CANVAS_W,
        "canvas_h": CANVAS_H,
        "x_min": float(x_min_px[0] / CANVAS_W),
        "x_max": float(x_max_px[0] / CANVAS_W),
        "y_top": float(y_top_px[0] / CANVAS_H),
        "y_bot": float(y_bot_px[0] / CANVAS_H),
        "world_min": verts.min(axis=0).tolist(),
        "world_max": verts.max(axis=0).tolist(),
    }

    return RigMeshData(
        vertices=verts,
        vertex_normals=v_normals,
        triangles=triangles,
        tri_uvs=tri_uvs,
        pos_map=pos_map,
        norm_map=norm_map,
        uv_mask=uv_mask,
        front_silhouette=front_silhouette if False else front_sil,
        back_silhouette=back_sil,
        rig_bounds=rig_bounds,
    )
