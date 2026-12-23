"""Convert a PSXME rigged GLB into a standard T-pose Mixamo FBX for toyxyz_RGBMocap, Blender, Unity, Unreal & Godot."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def find_blender_executable() -> str | None:
    """Locate a local Blender installation (env override, PATH, Steam, or Program Files)."""
    env_bin = os.environ.get("PSXME_BLENDER_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin

    in_path = shutil.which("blender")
    if in_path:
        return in_path

    candidates = [
        r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe",
        r"C:\Program Files\Steam\steamapps\common\Blender\blender.exe",
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ]
    candidates.extend(sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender*\blender.exe"), reverse=True))
    for path in candidates:
        if Path(path).is_file():
            return path
    return None


_BLENDER_CONVERT_SCRIPT = r'''
import math
import re
import sys
import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
in_glb, out_fbx = argv[0], argv[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=in_glb)

depsgraph = bpy.context.evaluated_depsgraph_get()
src_arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
if src_arm is None:
    raise RuntimeError("No armature found in input GLB")

meshes = [
    o for o in bpy.context.scene.objects
    if o.type == "MESH" and (len(o.vertex_groups) > 0 or o.name == "PSXME_Modular_Hair")
]
if not meshes:
    raise RuntimeError("No character meshes found in input GLB")


def _strip_dup_suffix(name: str) -> str:
    return re.sub(r"(?:[._]\d+)+$", "", name.strip()).lower()


def find_pbone(arm_obj, aliases):
    by_lower = {pb.name.lower(): pb for pb in arm_obj.pose.bones}
    for name in aliases:
        pb = by_lower.get(name.lower())
        if pb is not None:
            return pb
    # Fallback: match ignoring glTF/Blender duplicate suffixes (.001, _1, etc.)
    by_clean = {}
    for pb in arm_obj.pose.bones:
        by_clean.setdefault(_strip_dup_suffix(pb.name), pb)
    for name in aliases:
        pb = by_clean.get(_strip_dup_suffix(name))
        if pb is not None:
            return pb
    return None


def rotate_bone_to_world_dir(arm_obj, pbone, target_dir):
    """Rotate a pose bone in world space so its head->tail vector points along target_dir."""
    if pbone is None:
        return
    bpy.context.view_layer.update()
    mw = arm_obj.matrix_world
    head_w = mw @ pbone.head
    tail_w = mw @ pbone.tail
    cur_vec = tail_w - head_w
    if cur_vec.length < 1e-5:
        return
    cur_dir = cur_vec.normalized()
    tgt_dir = target_dir.normalized()
    rot_w = cur_dir.rotation_difference(tgt_dir)
    # Apply world-space rotation delta to the bone's matrix
    mat_w = mw @ pbone.matrix
    loc, rot, scale = mat_w.decompose()
    new_mat_w = Matrix.Translation(loc) @ (rot_w @ rot).to_matrix().to_4x4() @ Matrix.Diagonal((scale.x, scale.y, scale.z, 1.0))
    pbone.matrix = mw.inverted() @ new_mat_w
    bpy.context.view_layer.update()


# 1. Pose arms into a clean standard Mixamo T-Pose (Left -> +X, Right -> -X)
pb_l_arm = find_pbone(src_arm, ["UpperArm.L", "UpperArmL", "upper_arm_left", "mixamorig:LeftArm"])
pb_l_fore = find_pbone(src_arm, ["LowerArm.L", "LowerArmL", "forearm_left", "mixamorig:LeftForeArm"])
pb_l_hand = find_pbone(src_arm, ["Hand.L", "HandL", "hand_left", "mixamorig:LeftHand"])
pb_r_arm = find_pbone(src_arm, ["UpperArm.R", "UpperArmR", "upper_arm_right", "mixamorig:RightArm"])
pb_r_fore = find_pbone(src_arm, ["LowerArm.R", "LowerArmR", "forearm_right", "mixamorig:RightForeArm"])
pb_r_hand = find_pbone(src_arm, ["Hand.R", "HandR", "hand_right", "mixamorig:RightHand"])

# Ensure quaternion mode so matrix assignment works cleanly
for pb in src_arm.pose.bones:
    pb.rotation_mode = 'QUATERNION'

for pb, vec in (
    (pb_l_arm, Vector((1.0, 0.0, 0.0))),
    (pb_l_fore, Vector((1.0, 0.0, 0.0))),
    (pb_l_hand, Vector((1.0, 0.0, 0.0))),
    (pb_r_arm, Vector((-1.0, 0.0, 0.0))),
    (pb_r_fore, Vector((-1.0, 0.0, 0.0))),
    (pb_r_hand, Vector((-1.0, 0.0, 0.0))),
):
    rotate_bone_to_world_dir(src_arm, pb, vec)

bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()


def pbone_world_ht(aliases, fallback_h=None, fallback_t=None):
    pb = find_pbone(src_arm, aliases)
    if pb is None:
        return fallback_h, fallback_t
    mw = src_arm.matrix_world
    return (mw @ pb.head).copy(), (mw @ pb.tail).copy()


# Measure exact T-pose joint world positions from the posed source armature
hip_h, hip_t = pbone_world_ht(["Hip", "pelvis", "mixamorig:Hips"])
chest_h, chest_t = pbone_world_ht(["Chest", "chest", "mixamorig:Spine2"])
spine_h, _ = pbone_world_ht(["spine", "mixamorig:Spine"])
neck_h, neck_t = pbone_world_ht(["neck", "mixamorig:Neck"])
head_h, head_t = pbone_world_ht(["Head", "head", "mixamorig:Head"])

l_arm_h, l_arm_t = pbone_world_ht(["UpperArm.L", "UpperArmL", "upper_arm_left", "mixamorig:LeftArm"])
l_fore_h, l_fore_t = pbone_world_ht(["LowerArm.L", "LowerArmL", "forearm_left", "mixamorig:LeftForeArm"])
l_hand_h, l_hand_t = pbone_world_ht(["Hand.L", "HandL", "hand_left", "mixamorig:LeftHand"])

r_arm_h, r_arm_t = pbone_world_ht(["UpperArm.R", "UpperArmR", "upper_arm_right", "mixamorig:RightArm"])
r_fore_h, r_fore_t = pbone_world_ht(["LowerArm.R", "LowerArmR", "forearm_right", "mixamorig:RightForeArm"])
r_hand_h, r_hand_t = pbone_world_ht(["Hand.R", "HandR", "hand_right", "mixamorig:RightHand"])

l_upleg_h, l_upleg_t = pbone_world_ht(["Upperleg.L", "UpperlegL", "thigh_left", "mixamorig:LeftUpLeg"])
l_leg_h, l_leg_t = pbone_world_ht(["Lowerleg.L", "LowerlegL", "shin.L", "shinL", "mixamorig:LeftLeg"])
l_foot_h, l_foot_t = pbone_world_ht(["Foot.L", "FootL", "foot_left", "mixamorig:LeftFoot"])

r_upleg_h, r_upleg_t = pbone_world_ht(["Upperleg.R", "UpperlegR", "thigh_right", "mixamorig:RightUpLeg"])
r_leg_h, r_leg_t = pbone_world_ht(["Lowerleg.R", "LowerlegR", "shin.R", "shinR", "mixamorig:RightLeg"])
r_foot_h, r_foot_t = pbone_world_ht(["Foot.R", "FootR", "foot_right", "mixamorig:RightFoot"])


# 2. Bake every mesh into evaluated T-pose world space (clearing parent & old armature modifier)
baked_meshes = []
for obj in list(meshes):
    eval_obj = obj.evaluated_get(depsgraph)
    new_mesh = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph)
    new_mesh.transform(eval_obj.matrix_world)
    new_obj = bpy.data.objects.new(obj.name + "_Mixamo", new_mesh)
    bpy.context.scene.collection.objects.link(new_obj)
    # Copy vertex group names & weights from original mesh
    for vg in obj.vertex_groups:
        new_obj.vertex_groups.new(name=vg.name)
    for v_idx, v in enumerate(obj.data.vertices):
        if v_idx >= len(new_mesh.vertices):
            break
        for g in v.groups:
            vg_name = obj.vertex_groups[g.group].name
            new_obj.vertex_groups[vg_name].add([v_idx], g.weight, 'REPLACE')
    baked_meshes.append((new_obj, obj.name == "PSXME_Modular_Hair"))

# Remove old objects (old meshes, old armature, empty GLTF root nodes)
for obj in list(bpy.data.objects):
    if obj not in [m[0] for m in baked_meshes]:
        bpy.data.objects.remove(obj, do_unlink=True)

# Measure total body height from baked body mesh to compute clean crown/toe positions
body_verts = [v.co for m, is_hair in baked_meshes if not is_hair for v in m.data.vertices]
min_z = min(v.z for v in body_verts)
max_z = max(v.z for v in body_verts)
body_h = max(max_z - min_z, 0.5)

# Shift meshes & joint coordinates so feet sit cleanly at Z = 0, and flatten bottom sole vertices
# to Z = 0 so low-poly PSX feet have a clean 2D heel+toe sole patch for RGBMocap contact solving!
z_shift = Vector((0.0, 0.0, -min_z))
sole_snap_z = body_h * 0.018
for m, is_hair in baked_meshes:
    for v in m.data.vertices:
        v.co += z_shift
        if not is_hair and v.co.z <= sole_snap_z:
            v.co.z = 0.0
    m.data.update()


def shift(pt):
    return (pt + z_shift) if pt is not None else None


hip_h, hip_t = shift(hip_h), shift(hip_t)
chest_h, chest_t = shift(chest_h), shift(chest_t)
spine_h = shift(spine_h)
neck_h, neck_t = shift(neck_h), shift(neck_t)
head_h, head_t = shift(head_h), shift(head_t)

l_arm_h, l_arm_t = shift(l_arm_h), shift(l_arm_t)
l_fore_h, l_fore_t = shift(l_fore_h), shift(l_fore_t)
l_hand_h, l_hand_t = shift(l_hand_h), shift(l_hand_t)

r_arm_h, r_arm_t = shift(r_arm_h), shift(r_arm_t)
r_fore_h, r_fore_t = shift(r_fore_h), shift(r_fore_t)
r_hand_h, r_hand_t = shift(r_hand_h), shift(r_hand_t)

l_upleg_h, l_upleg_t = shift(l_upleg_h), shift(l_upleg_t)
l_leg_h, l_leg_t = shift(l_leg_h), shift(l_leg_t)
l_foot_h, l_foot_t = shift(l_foot_h), shift(l_foot_t)

r_upleg_h, r_upleg_t = shift(r_upleg_h), shift(r_upleg_t)
r_leg_h, r_leg_t = shift(r_leg_h), shift(r_leg_t)
r_foot_h, r_foot_t = shift(r_foot_h), shift(r_foot_t)

# Derive clean Mixamo spine chain: Hips -> Spine -> Spine1 -> Spine2 -> Neck -> Head
hips_pos = hip_h if hip_h is not None else Vector((0.0, 0.0, body_h * 0.52))
torso_top = neck_h if neck_h is not None else (
    head_h - Vector((0.0, 0.0, body_h * 0.035)) if head_h is not None else Vector((0.0, 0.0, body_h * 0.84))
)
if torso_top.z <= hips_pos.z + 0.15:
    torso_top = hips_pos + Vector((0.0, 0.0, body_h * 0.30))

spine_p0 = hips_pos.lerp(torso_top, 0.18)
spine_p1 = hips_pos.lerp(torso_top, 0.45)
spine_p2 = hips_pos.lerp(torso_top, 0.72)
neck_p0 = torso_top
head_p0 = head_h if (head_h is not None and head_h.z > neck_p0.z + 0.02) else (neck_p0 + Vector((0.0, 0.0, body_h * 0.04)))
head_p1 = Vector((head_p0.x, head_p0.y, body_h))
if head_p1.z <= head_p0.z + 0.05:
    head_p1 = head_p0 + Vector((0.0, 0.0, body_h * 0.14))

# 3. Create standard 22-bone Mixamo Armature
arm_data = bpy.data.armatures.new("Armature")
arm_obj = bpy.data.objects.new("Armature", arm_data)
bpy.context.scene.collection.objects.link(arm_obj)
bpy.context.view_layer.objects.active = arm_obj
bpy.ops.object.mode_set(mode='EDIT')
eb = arm_data.edit_bones


def add_bone(name, head, tail, parent=None, connected=False):
    b = eb.new(name)
    b.head = head.copy()
    t = tail.copy()
    if (t - b.head).length < 0.015:
        t = b.head + Vector((0.0, 0.0, 0.05))
    b.tail = t
    if parent is not None:
        b.parent = parent
        b.use_connect = connected
    b.roll = 0.0
    return b


b_hips = add_bone("mixamorig:Hips", hips_pos, spine_p0)
b_spine = add_bone("mixamorig:Spine", spine_p0, spine_p1, b_hips, connected=True)
b_spine1 = add_bone("mixamorig:Spine1", spine_p1, spine_p2, b_spine, connected=True)
b_spine2 = add_bone("mixamorig:Spine2", spine_p2, neck_p0, b_spine1, connected=True)
b_neck = add_bone("mixamorig:Neck", neck_p0, head_p0, b_spine2, connected=True)
b_head = add_bone("mixamorig:Head", head_p0, head_p1, b_neck, connected=True)


def build_arm_chain(side_prefix, sign, arm_h, fore_h, hand_h, hand_t):
    if arm_h is None:
        arm_h = Vector((sign * body_h * 0.11, spine_p2.y, neck_p0.z - body_h * 0.04))
    if fore_h is None:
        fore_h = arm_h + Vector((sign * body_h * 0.15, 0.0, 0.0))
    if hand_h is None:
        hand_h = fore_h + Vector((sign * body_h * 0.14, 0.0, 0.0))
    if hand_t is None or (hand_t - hand_h).length < 0.03:
        hand_t = hand_h + Vector((sign * body_h * 0.06, 0.0, 0.0))

    # Keep arm chain cleanly horizontal in T-pose
    sh_head = Vector((sign * body_h * 0.04, arm_h.y, arm_h.z + body_h * 0.015))
    b_sh = add_bone(f"mixamorig:{side_prefix}Shoulder", sh_head, arm_h, b_spine2, connected=False)
    b_arm = add_bone(f"mixamorig:{side_prefix}Arm", arm_h, fore_h, b_sh, connected=True)
    b_fore = add_bone(f"mixamorig:{side_prefix}ForeArm", fore_h, hand_h, b_arm, connected=True)
    add_bone(f"mixamorig:{side_prefix}Hand", hand_h, hand_t, b_fore, connected=True)


def build_leg_chain(side_prefix, sign, upleg_h, leg_h, foot_h):
    if upleg_h is None:
        upleg_h = Vector((sign * body_h * 0.06, hips_pos.y, hips_pos.z - body_h * 0.03))
    if leg_h is None:
        leg_h = Vector((upleg_h.x, upleg_h.y, body_h * 0.28))
    if foot_h is None:
        foot_h = Vector((upleg_h.x, upleg_h.y, body_h * 0.055))
    else:
        # Ensure ankle sits clearly above the sole so RGBMocap's sole/contact registration always captures foot vertices
        foot_h = Vector((foot_h.x, foot_h.y, max(foot_h.z, body_h * 0.045)))
    toe_h = Vector((foot_h.x, foot_h.y - body_h * 0.075, max(0.01, body_h * 0.012)))
    toe_t = Vector((foot_h.x, toe_h.y - body_h * 0.045, max(0.01, body_h * 0.012)))

    b_up = add_bone(f"mixamorig:{side_prefix}UpLeg", upleg_h, leg_h, b_hips, connected=False)
    b_lg = add_bone(f"mixamorig:{side_prefix}Leg", leg_h, foot_h, b_up, connected=True)
    b_ft = add_bone(f"mixamorig:{side_prefix}Foot", foot_h, toe_h, b_lg, connected=True)
    add_bone(f"mixamorig:{side_prefix}ToeBase", toe_h, toe_t, b_ft, connected=True)


build_arm_chain("Left", 1.0, l_arm_h, l_fore_h, l_hand_h, l_hand_t)
build_arm_chain("Right", -1.0, r_arm_h, r_fore_h, r_hand_h, r_hand_t)
build_leg_chain("Left", 1.0, l_upleg_h, l_leg_h, l_foot_h)
build_leg_chain("Right", -1.0, r_upleg_h, r_leg_h, r_foot_h)

bpy.ops.object.mode_set(mode='OBJECT')

# 4. Remap vertex groups from PSX pack / Classic Male bone names -> mixamorig:*
BONE_REMAP = {
    "hip": "mixamorig:Hips",
    "pelvis": "mixamorig:Hips",
    "spine": "mixamorig:Spine",
    "chest": "mixamorig:Spine2",
    "neck": "mixamorig:Neck",
    "head": "mixamorig:Head",
    "shoulder_left": "mixamorig:LeftShoulder",
    "shoulder_right": "mixamorig:RightShoulder",
    "upperarm.l": "mixamorig:LeftArm",
    "upperarml": "mixamorig:LeftArm",
    "upper_arm_left": "mixamorig:LeftArm",
    "lowerarm.l": "mixamorig:LeftForeArm",
    "lowerarml": "mixamorig:LeftForeArm",
    "forearm_left": "mixamorig:LeftForeArm",
    "hand.l": "mixamorig:LeftHand",
    "handl": "mixamorig:LeftHand",
    "hand_left": "mixamorig:LeftHand",
    "upperarm.r": "mixamorig:RightArm",
    "upperarmr": "mixamorig:RightArm",
    "upper_arm_right": "mixamorig:RightArm",
    "lowerarm.r": "mixamorig:RightForeArm",
    "lowerarmr": "mixamorig:RightForeArm",
    "forearm_right": "mixamorig:RightForeArm",
    "hand.r": "mixamorig:RightHand",
    "handr": "mixamorig:RightHand",
    "hand_right": "mixamorig:RightHand",
    "upperleg.l": "mixamorig:LeftUpLeg",
    "upperlegl": "mixamorig:LeftUpLeg",
    "thigh_left": "mixamorig:LeftUpLeg",
    "lowerleg.l": "mixamorig:LeftLeg",
    "lowerlegl": "mixamorig:LeftLeg",
    "shin.l": "mixamorig:LeftLeg",
    "shinl": "mixamorig:LeftLeg",
    "foot.l": "mixamorig:LeftFoot",
    "footl": "mixamorig:LeftFoot",
    "foot_left": "mixamorig:LeftFoot",
    "upperleg.r": "mixamorig:RightUpLeg",
    "upperlegr": "mixamorig:RightUpLeg",
    "thigh_right": "mixamorig:RightUpLeg",
    "lowerleg.r": "mixamorig:RightLeg",
    "lowerlegr": "mixamorig:RightLeg",
    "shin.r": "mixamorig:RightLeg",
    "shinr": "mixamorig:RightLeg",
    "foot.r": "mixamorig:RightFoot",
    "footr": "mixamorig:RightFoot",
    "foot_right": "mixamorig:RightFoot",
}


def map_vgroup_name(old_name: str) -> str:
    low = old_name.lower()
    if low in BONE_REMAP:
        return BONE_REMAP[low]
    clean = _strip_dup_suffix(old_name)
    if clean in BONE_REMAP:
        return BONE_REMAP[clean]
    if low.startswith("mixamorig:"):
        return old_name
    # Merge Classic Male finger weights cleanly into LeftHand / RightHand
    if any(k in clean for k in ("thumb", "f_middle", "finger")):
        if clean.endswith(".l") or clean.endswith("l") or "left" in clean:
            return "mixamorig:LeftHand"
        if clean.endswith(".r") or clean.endswith("r") or "right" in clean:
            return "mixamorig:RightHand"
    return "mixamorig:Hips"


for m_obj, is_hair in baked_meshes:
    if is_hair:
        m_obj.vertex_groups.clear()
        vg = m_obj.vertex_groups.new(name="mixamorig:Head")
        vg.add(list(range(len(m_obj.data.vertices))), 1.0, 'REPLACE')
    else:
        # Accumulate weights into target Mixamo vertex groups
        accum = {}
        for v in m_obj.data.vertices:
            for g in v.groups:
                old_name = m_obj.vertex_groups[g.group].name
                new_name = map_vgroup_name(old_name)
                accum.setdefault(new_name, {})[v.index] = accum.get(new_name, {}).get(v.index, 0.0) + g.weight
        m_obj.vertex_groups.clear()
        for new_name, weights in accum.items():
            vg = m_obj.vertex_groups.new(name=new_name)
            for v_idx, w in weights.items():
                vg.add([v_idx], min(1.0, w), 'REPLACE')

    m_obj.parent = arm_obj
    mod = m_obj.modifiers.new(name="Armature", type='ARMATURE')
    mod.object = arm_obj

# 5. Pack embedded PSX textures and export standard binary Mixamo FBX
bpy.ops.file.pack_all()
bpy.ops.export_scene.fbx(
    filepath=out_fbx,
    use_selection=False,
    object_types={'ARMATURE', 'MESH'},
    use_mesh_modifiers=False,
    add_leaf_bones=False,
    bake_anim=False,
    path_mode='COPY',
    embed_textures=True,
    axis_forward='-Z',
    axis_up='Y',
)
print("MIXAMO_FBX_OK")
'''


def convert_glb_to_mixamo_fbx(glb_bytes: bytes) -> bytes:
    """Convert a PSXME rigged GLB byte payload into a T-pose Mixamo FBX with embedded textures."""
    blender_exe = find_blender_executable()
    if not blender_exe:
        raise RuntimeError(
            "Blender not found. Install Blender (or set PSXME_BLENDER_BIN) to export Mixamo FBX for RGBMocap."
        )

    with tempfile.TemporaryDirectory(prefix="psxme_mixamo_") as tmp:
        tmp_dir = Path(tmp)
        in_glb = tmp_dir / "character.glb"
        out_fbx = tmp_dir / "character_mixamo.fbx"
        script_py = tmp_dir / "convert.py"

        in_glb.write_bytes(glb_bytes)
        script_py.write_text(_BLENDER_CONVERT_SCRIPT, encoding="utf-8")

        proc = subprocess.run(
            [blender_exe, "--background", "--python", str(script_py), "--", str(in_glb), str(out_fbx)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if proc.returncode != 0 or not out_fbx.is_file():
            err = (proc.stderr or proc.stdout or "Unknown Blender error").strip()[-800:]
            raise RuntimeError(f"Mixamo FBX conversion failed: {err}")

        return out_fbx.read_bytes()
