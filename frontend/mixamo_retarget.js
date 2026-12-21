/**
 * Real-time Mixamo FBX animation loader & world-space delta retargeter for male_casual.fbx.
 * Keeps an invisible Mixamo skeleton driven by THREE.AnimationMixer and transfers exact
 * world-space rotation deltas onto male_casual.fbx's A-pose skeleton with automatic T-pose arm calibration.
 */

import * as THREE from 'three';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';

export const MIXAMO_CLIPS = {
  idle: '/assets/animations/idle.fbx',
  walk: '/assets/animations/walking.fbx',
  run: '/assets/animations/running.fbx',
  strafe_left: '/assets/animations/left%20strafe%20walking.fbx',
  strafe_right: '/assets/animations/right%20strafe%20walking.fbx',
  strafe_left_run: '/assets/animations/left%20strafe.fbx',
  strafe_right_run: '/assets/animations/right%20strafe.fbx',
  jump: '/assets/animations/jump.fbx',
  turn_left: '/assets/animations/left%20turn.fbx',
  turn_right: '/assets/animations/right%20turn.fbx',
};

// Top-down hierarchy order: Mixamo canonical bone -> male_casual.fbx bone
const BONE_MAP = [
  ['mixamorighips', 'pelvis'],
  ['mixamorigspine', 'spine'],
  ['mixamorigspine2', 'chest'],
  ['mixamorigneck', 'neck'],
  ['mixamorighead', 'head'],
  ['mixamorigleftshoulder', 'shoulder_left'],
  ['mixamorigleftarm', 'upper_arm_left'],
  ['mixamorigleftforearm', 'forearm_left'],
  ['mixamoriglefthand', 'hand_left'],
  ['mixamoriglefthandthumb1', 'thumb.01.L'],
  ['mixamoriglefthandthumb2', 'thumb.02.L'],
  ['mixamoriglefthandmiddle1', 'f_middle.01.L'],
  ['mixamorigrightshoulder', 'shoulder_right'],
  ['mixamorigrightarm', 'upper_arm_right'],
  ['mixamorigrightforearm', 'forearm_right'],
  ['mixamorigrighthand', 'hand_right'],
  ['mixamorigrighthandthumb1', 'thumb.01.R'],
  ['mixamorigrighthandthumb2', 'thumb.02.R'],
  ['mixamorigrighthandmiddle1', 'f_middle.01.R'],
  ['mixamorigleftupleg', 'thigh_left'],
  ['mixamorigleftleg', 'shin.L'],
  ['mixamorigleftfoot', 'foot_left'],
  ['mixamorigrightupleg', 'thigh_right'],
  ['mixamorigrightleg', 'shin.R'],
  ['mixamorigrightfoot', 'foot_right'],
];

function normBoneName(name) {
  return String(name || '').replace(/[:_.\s]/g, '').toLowerCase();
}

/**
 * Remove horizontal X/Z root motion from Hips position tracks so locomotion loops in-place
 * while retaining natural vertical hip bob & jump lift.
 */
function makeClipInPlace(clip) {
  const cloned = clip.clone();
  for (const track of cloned.tracks) {
    if (track.name.endsWith('.position') && normBoneName(track.name).includes('hips')) {
      const vals = track.values;
      if (vals.length >= 3) {
        const x0 = vals[0];
        const z0 = vals[2];
        for (let i = 0; i < vals.length; i += 3) {
          vals[i] = x0;
          vals[i + 2] = z0;
        }
      }
    }
  }
  return cloned;
}

export class MixamoRetargeter {
  constructor() {
    this.loader = new FBXLoader();
    this.srcRoot = null;
    this.mixer = null;
    this.actions = {};
    this.currentAction = null;
    this.currentClipName = null;
    this.pairs = [];
    this.ready = false;

    this.srcHips = null;
    this.dstPelvis = null;
    this.srcHipsRestY = 1.0;
    this.dstPelvisRestPos = new THREE.Vector3();
    this.heightRatio = 1.0;
    this.dstPelvisWorldScale = 1.0;

    // Reusable scratch math objects (zero GC per frame)
    this._qSrcCur = new THREE.Quaternion();
    this._qDelta = new THREE.Quaternion();
    this._qDstTarget = new THREE.Quaternion();
    this._qParentInv = new THREE.Quaternion();
    this._vSrcHips = new THREE.Vector3();
  }

  async init(dstBonesByName, dstRoot) {
    const idleFbx = await this._loadFbx(MIXAMO_CLIPS.idle);

    // Strip any meshes from the invisible Mixamo driver rig
    const toRemove = [];
    idleFbx.traverse((c) => {
      if (c.isMesh) toRemove.push(c);
    });
    toRemove.forEach((m) => m.parent?.remove(m));

    this.srcRoot = idleFbx;
    this.srcRoot.updateMatrixWorld(true);

    // Map source Mixamo bones by normalized name
    const srcByNorm = {};
    this.srcRoot.traverse((c) => {
      if (c.isBone) {
        srcByNorm[normBoneName(c.name)] = c;
      }
    });

    // Map destination male_casual.fbx bones by normalized name (handles FBXLoader stripping dots: shin.L -> shinL)
    const dstByNorm = {};
    for (const [rawName, bone] of Object.entries(dstBonesByName)) {
      dstByNorm[normBoneName(rawName)] = bone;
    }

    // Compute world-space rest pose quaternions for both skeletons
    dstRoot.updateMatrixWorld(true);

    // Measure male_casual.fbx A-pose arm downward angles so Mixamo T-pose deltas align cleanly
    const armTPoseFix = this._computeArmTPoseCorrections(dstByNorm);

    this.pairs = [];
    for (const [srcKey, dstName] of BONE_MAP) {
      const dstKey = normBoneName(dstName);
      const srcBone = srcByNorm[srcKey];
      const dstBone = dstByNorm[dstKey];
      if (!srcBone || !dstBone) continue;

      const srcWorldRest = new THREE.Quaternion();
      srcBone.getWorldQuaternion(srcWorldRest);

      const dstWorldRest = new THREE.Quaternion();
      dstBone.getWorldQuaternion(dstWorldRest);

      // Pre-align A-pose arms to T-pose rest orientation so Mixamo arm deltas land naturally at sides
      if (armTPoseFix[dstKey]) {
        dstWorldRest.premultiply(armTPoseFix[dstKey]);
      }

      this.pairs.push({
        srcBone,
        dstBone,
        srcWorldRestInv: srcWorldRest.clone().invert(),
        dstWorldRest,
      });
    }

    // Track hips vertical bounce / jump height ratio
    this.srcHips = srcByNorm['mixamorighips'] || null;
    this.dstPelvis = dstBonesByName['pelvis'] || null;
    if (this.srcHips && this.dstPelvis) {
      const sv = new THREE.Vector3();
      const dv = new THREE.Vector3();
      this.srcHips.getWorldPosition(sv);
      this.dstPelvis.getWorldPosition(dv);
      this.srcHipsRestY = sv.y;
      this.dstPelvisRestPos.copy(this.dstPelvis.position);
      const ws = new THREE.Vector3();
      this.dstPelvis.parent?.getWorldScale(ws);
      this.dstPelvisWorldScale = ws.y > 1e-5 ? ws.y : 1.0;
      this.heightRatio = sv.y > 0.01 ? dv.y / sv.y : 1.0;
    }

    // Create AnimationMixer and register idle clip immediately
    this.mixer = new THREE.AnimationMixer(this.srcRoot);
    if (idleFbx.animations && idleFbx.animations.length > 0) {
      this._registerClip('idle', idleFbx.animations[0]);
    }

    // Load all remaining Mixamo locomotion clips in parallel
    const entries = Object.entries(MIXAMO_CLIPS).filter(([k]) => k !== 'idle');
    await Promise.all(
      entries.map(async ([name, url]) => {
        try {
          const fbx = await this._loadFbx(url);
          if (fbx.animations && fbx.animations.length > 0) {
            this._registerClip(name, fbx.animations[0]);
          }
        } catch (err) {
          console.warn(`Failed loading Mixamo clip ${name}:`, err);
        }
      })
    );

    this.ready = true;
    this.play('idle', 0);
    return Object.keys(this.actions);
  }

  _computeArmTPoseCorrections(dstBones) {
    const fixes = {};
    const alignLimbToAxis = (upperName, lowerName, chainNames, targetAxis) => {
      const upper = dstBones[upperName];
      const lower = dstBones[lowerName];
      if (!upper || !lower) return;
      const p0 = new THREE.Vector3();
      const p1 = new THREE.Vector3();
      upper.getWorldPosition(p0);
      lower.getWorldPosition(p1);
      const curDir = p1.sub(p0).normalize();
      if (curDir.lengthSq() < 0.01) return;
      const qFix = new THREE.Quaternion().setFromUnitVectors(curDir, targetAxis);
      for (const name of chainNames) {
        fixes[name] = qFix.clone();
      }
    };
    // Mixamo T-pose: LeftArm points +X (character's left), RightArm points -X (character's right)
    alignLimbToAxis(
      'upperarmleft',
      'forearmleft',
      ['upperarmleft', 'forearmleft', 'handleft', 'thumb01l', 'thumb02l', 'fmiddle01l'],
      new THREE.Vector3(1, 0, 0)
    );
    alignLimbToAxis(
      'upperarmright',
      'forearmright',
      ['upperarmright', 'forearmright', 'handright', 'thumb01r', 'thumb02r', 'fmiddle01r'],
      new THREE.Vector3(-1, 0, 0)
    );
    return fixes;
  }

  _registerClip(name, rawClip) {
    const clip = makeClipInPlace(rawClip);
    clip.name = name;
    const action = this.mixer.clipAction(clip);
    if (name === 'jump') {
      action.setLoop(THREE.LoopOnce, 1);
      action.clampWhenFinished = true;
    } else {
      action.setLoop(THREE.LoopRepeat, Infinity);
    }
    this.actions[name] = action;
  }

  _loadFbx(url) {
    return new Promise((resolve, reject) => {
      this.loader.load(url, resolve, undefined, reject);
    });
  }

  play(name, fadeSec = 0.16) {
    if (!this.ready || !this.actions[name]) return false;
    if (this.currentClipName === name && name !== 'jump') return true;

    const next = this.actions[name];
    next.reset();
    next.enabled = true;
    next.setEffectiveTimeScale(1.0);
    next.setEffectiveWeight(1.0);
    next.play();

    if (this.currentAction && this.currentAction !== next && fadeSec > 0) {
      this.currentAction.crossFadeTo(next, fadeSec, false);
    }
    this.currentAction = next;
    this.currentClipName = name;
    return true;
  }

  update(dt, dstRoot) {
    if (!this.ready || !this.mixer) return;
    this.mixer.update(Math.min(dt, 0.05));
    this.srcRoot.updateMatrixWorld(true);
    dstRoot.updateMatrixWorld(true);

    // Apply vertical hips bounce / jump offset
    if (this.srcHips && this.dstPelvis) {
      this.srcHips.getWorldPosition(this._vSrcHips);
      const dyWorld = (this._vSrcHips.y - this.srcHipsRestY) * this.heightRatio;
      const dyLocal = dyWorld / this.dstPelvisWorldScale;
      this.dstPelvis.position.set(
        this.dstPelvisRestPos.x,
        this.dstPelvisRestPos.y + dyLocal,
        this.dstPelvisRestPos.z
      );
    }

    // World-space rotation delta retargeting in top-down hierarchy order
    for (const pair of this.pairs) {
      pair.srcBone.getWorldQuaternion(this._qSrcCur);
      this._qDelta.copy(this._qSrcCur).multiply(pair.srcWorldRestInv);
      this._qDstTarget.copy(this._qDelta).multiply(pair.dstWorldRest);

      if (pair.dstBone.parent) {
        pair.dstBone.parent.updateWorldMatrix(true, false);
        pair.dstBone.parent.getWorldQuaternion(this._qParentInv);
        this._qParentInv.invert();
        pair.dstBone.quaternion.copy(this._qParentInv).multiply(this._qDstTarget);
      } else {
        pair.dstBone.quaternion.copy(this._qDstTarget);
      }
      pair.dstBone.updateMatrixWorld(false);
    }
  }
}
