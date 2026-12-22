import * as THREE from 'three';
import { clone } from 'three/addons/utils/SkeletonUtils.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { zipSync, strToU8 } from 'three/addons/libs/fflate.module.js';

// Copy the selected rig without serializing editor caches (including live bone references).
export function snapshotRig(root, rest, pelvisRest) {
  const cache = new Map();
  let copy;
  try {
    root.traverse(node => {
      cache.set(node, node.userData);
      node.userData = {};
    });
    copy = clone(root);
  } finally {
    for (const [node, data] of cache) node.userData = data;
  }
  copy.position.set(0, 0, 0);
  copy.quaternion.identity();
  const seen = new Set();
  let skins = 0;
  copy.traverseVisible(node => {
    node.animations = [];
    if (node.isBone && !seen.has(node.name)) {
      seen.add(node.name);
      if (rest[node.name]) node.quaternion.copy(rest[node.name]);
      if (pelvisRest && ['Hip', 'pelvis'].includes(node.name)) node.position.copy(pelvisRest);
    }
    if (!node.isMesh) return;
    if (node.isSkinnedMesh && node.skeleton.bones.length) skins++;
    const hair = node.name === 'PSXME_Modular_Hair';
    node.material = new THREE.MeshStandardMaterial({
      name: hair ? 'PSXME_Hair' : 'PSXME_Body',
      map: node.material.map ?? null,
      roughness: 0.92,
      side: hair ? THREE.DoubleSide : THREE.FrontSide,
    });
  });
  if (!skins) throw new Error('Wait for the skinned character to load');
  copy.updateMatrixWorld(true);
  return copy;
}

export async function writeGLB(copy) {
  try {
    return await new GLTFExporter().parseAsync(copy, {
      binary: true, onlyVisible: true, animations: [], trs: true,
    });
  } finally {
    copy.traverseVisible(node => { if (node.isMesh) node.material.dispose(); });
  }
}

const shader = `shader_type spatial;
render_mode cull_disabled, unshaded;
uniform sampler2D atlas : source_color, filter_nearest, repeat_disable;
uniform float snap_height : hint_range(0.0, 720.0) = 240.0;

void vertex() {
    vec4 clip = PROJECTION_MATRIX * MODELVIEW_MATRIX * vec4(VERTEX, 1.0);
    if (snap_height > 0.0 && clip.w > 0.0001) {
        vec2 grid = vec2(VIEWPORT_SIZE.x / VIEWPORT_SIZE.y, 1.0) * snap_height * 0.5;
        clip.xy = round(clip.xy / clip.w * grid) / grid * clip.w;
    }
    POSITION = clip;
}

void fragment() {
    ALBEDO = texture(atlas, UV).rgb;
}
`;

const setup = `extends Node3D

@export_range(0, 720) var snap_height: int = 240

func _ready() -> void:
    var folder: String = get_script().resource_path.get_base_dir()
    var shader := load(folder.path_join("psx.gdshader")) as Shader
    for node in find_children("*", "MeshInstance3D", true, false):
        var body := node as MeshInstance3D
        if not body.mesh:
            continue
        for index in range(body.mesh.get_surface_count()):
            var original := body.get_active_material(index) as BaseMaterial3D
            if not original or not original.albedo_texture:
                continue
            var material := ShaderMaterial.new()
            material.shader = shader
            material.set_shader_parameter("atlas", original.albedo_texture)
            material.set_shader_parameter("snap_height", float(snap_height))
            body.set_surface_override_material(index, material)
`;

export function godotBundle(glb) {
  return zipSync({
    'PSXME/character.glb': new Uint8Array(glb),
    'PSXME/psx.gdshader': strToU8(shader),
    'PSXME/character.gd': strToU8(setup),
    'PSXME/character.tscn': strToU8(`[gd_scene load_steps=3 format=3]

[ext_resource type="PackedScene" path="character.glb" id="1_model"]
[ext_resource type="Script" path="character.gd" id="2_setup"]

[node name="PSXME" type="Node3D"]
script = ExtResource("2_setup")

[node name="Character" parent="." instance=ExtResource("1_model")]
`),
    'PSXME/README.txt': strToU8(`Godot 4
Extract the PSXME folder into your project. Wait for GLB import, then
instance character.tscn in a 3D scene with a camera. The shader runs
at game startup. Set Snap Height to 0 to disable vertex snapping.
Use character.glb directly for standard materials. The skeleton and
skin weights are included, with no animation clips or controller.
Keep the files together. Rename the folder for additional characters.
`),
  }, { level: 0 });
}
