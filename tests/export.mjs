import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import { unzipSync } from 'three/addons/libs/fflate.module.js';
import { snapshotRig, writeGLB, godotBundle } from '../frontend/character_export.js';

globalThis.window = { URL };
THREE.TextureLoader.prototype.load = () => new THREE.Texture();
globalThis.FileReader = class {
  async readAsArrayBuffer(blob) {
    this.result = await blob.arrayBuffer();
    this.onloadend();
  }
};

let count = 0;
for (const path of ['assets/packs/male/PSX_Male_Character_Pack.fbx',
  'assets/packs/female/PSX Female Pack.fbx', 'assets/male_casual.fbx']) {
  const file = readFileSync(path);
  const pack = new FBXLoader().parse(file.buffer.slice(file.byteOffset, file.byteOffset + file.length), '');
  const root = new THREE.Group();
  root.add(pack);
  root.position.x = 3;
  root.rotation.y = 1;
  const meshes = [];
  const bones = {};
  pack.traverse(node => {
    if (node.isSkinnedMesh) meshes.push(node);
    if (node.isBone) bones[node.name] ??= node;
  });
  pack.userData.outermostBones = bones;
  const pelvis = bones.Hip || bones.pelvis;
  const rest = pelvis.position.clone();
  const rotations = { [pelvis.name]: pelvis.quaternion.clone() };
  pelvis.position.y += 2;
  pelvis.rotation.x += 0.4;
  for (const selected of meshes.filter(mesh => mesh.name !== 'Hat')) {
    meshes.forEach(mesh => mesh.visible = mesh === selected);
    selected.material = new THREE.MeshStandardMaterial();
    const copy = snapshotRig(root, rotations, rest);
    assert.equal(copy.position.x, 0);
    assert.equal(root.position.x, 3);
    assert.equal(pack.userData.outermostBones, bones);
    assert.ok(copy.getObjectByName(pelvis.name).position.equals(rest));
    const buffer = await writeGLB(copy);
    const view = new DataView(buffer);
    assert.equal(view.getUint32(0, true), 0x46546c67);
    const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, view.getUint32(12, true))));
    assert.equal(gltf.animations, undefined);
    assert.equal(gltf.skins.length, 1);
    assert.equal(gltf.meshes.length, 1);
    const skin = gltf.skins[0];
    assert.equal(skin.joints.length, selected.skeleton.bones.length);
    assert.ok(skin.joints.every(id => gltf.nodes[id]));
    assert.equal(gltf.accessors[skin.inverseBindMatrices].count, skin.joints.length);
    const attrs = gltf.meshes[0].primitives[0].attributes;
    for (const key of ['JOINTS_0', 'WEIGHTS_0', 'TEXCOORD_0']) assert.ok(key in attrs);
    const archive = unzipSync(godotBundle(buffer));
    assert.deepEqual(archive['PSXME/character.glb'], new Uint8Array(buffer));
    for (const name of ['character.tscn', 'psx.gdshader', 'character.gd']) assert.ok(archive['PSXME/' + name]);
    count++;
  }
}
assert.equal(count, 9);
console.log('Verified nine skinned GLBs and Godot archives without animations.');
