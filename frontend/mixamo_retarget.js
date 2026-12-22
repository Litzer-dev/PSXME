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

// Top-down hierarchy order: Mixamo canonical bone -> candidate destination bone names
// Supports both PSX Male/Female Pack rigs (Hip, Chest, Head, UpperArm.L, LowerArm.L, Hand.L, Upperleg.L, Lowerleg.L, Foot.L)
// and legacy male_casual.fbx (pelvis, spine, chest, neck, head, upper_arm_left, forearm_left, etc.)
const BONE_MAP = [
  ['mixamorighips', ['pelvis', 'hip']],
  ['mixamorigspine', ['spine']],
  ['mixamorigspine2', ['chest']],
  ['mixamorigneck', ['neck']],
  ['mixamorighead', ['head']],
  ['mixamorigleftshoulder', ['shoulderleft']],
  ['mixamorigleftarm', ['upperarmleft', 'upperarml']],
  ['mixamorigleftforearm', ['forearmleft', 'lowerarml']],
  ['mixamoriglefthand', ['handleft', 'handl']],
  ['mixamoriglefthandthumb1', ['thumb01l']],
  ['mixamoriglefthandthumb2', ['thumb02l']],
  ['mixamoriglefthandmiddle1', ['fmiddle01l']],
  ['mixamorigrightshoulder', ['shoulderright']],
  ['mixamorigrightarm', ['upperarmright', 'upperarmr']],
  ['mixamorigrightforearm', ['forearmright', 'lowerarmr']],
  ['mixamorigrighthand', ['handright', 'handr']],
  ['mixamorigrighthandthumb1', ['thumb01r']],
  ['mixamorigrighthandthumb2', ['thumb02r']],
  ['mixamorigrighthandmiddle1', ['fmiddle01r']],
  ['mixamorigleftupleg', ['thighleft', 'upperlegl']],
  ['mixamorigleftleg', ['shinl', 'lowerlegl']],
  ['mixamorigleftfoot', ['footleft', 'footl']],
  ['mixamorigrightupleg', ['thighright', 'upperlegr']],
  ['mixamorigrightleg', ['shinr', 'lowerlegr']],
  ['mixamorigrightfoot', ['footright', 'footr']],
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
    if (!this.srcRoot) {
      const idleFbx = await this._loadFbx(MIXAMO_CLIPS.idle);

      // Strip any meshes from the invisible Mixamo driver rig
      const toRemove = [];
      idleFbx.traverse((c) => {
        if (c.isMesh) toRemove.push(c);
      });
      toRemove.forEach((m) => m.parent?.remove(m));

      this.srcRoot = idleFbx;
      this.srcRoot.updateMatrixWorld(true);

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
    }

    this.rebind(dstBonesByName, dstRoot);
    this.ready = true;
    this.play(this.currentClipName || 'idle', 0);
    return Object.keys(this.actions);
  }

  rebind(dstBonesByName, dstRoot) {
    if (!this.srcRoot) return;
    // Temporarily reset Mixamo skeleton to rest pose before capturing srcWorldRest
    const srcByNorm = {};
    this.srcRoot.traverse((c) => {
      if (c.isBone) {
        srcByNorm[normBoneName(c.name)] = c;
      }
    });
    if (!this._srcRestSaved) {
      this._srcWorldRestInv = {};
      this.srcRoot.updateMatrixWorld(true);
      for (const [k, b] of Object.entries(srcByNorm)) {
        const q = new THREE.Quaternion();
        b.getWorldQuaternion(q);
        this._srcWorldRestInv[k] = q.invert();
      }
      this.srcHips = srcByNorm['mixamorighips'] || null;
      if (this.srcHips) {
        const sv = new THREE.Vector3();
        this.srcHips.getWorldPosition(sv);
        this.srcHipsRestY = sv.y;
      }
      this._srcRestSaved = true;
    }

    // Map destination bones by normalized name
    const dstByNorm = {};
    for (const [rawName, bone] of Object.entries(dstBonesByName)) {
      dstByNorm[normBoneName(rawName)] = bone;
    }

    dstRoot.updateMatrixWorld(true);
    const armTPoseFix = this._computeArmTPoseCorrections(dstByNorm);

    this.pairs = [];
    for (const [srcKey, dstCandidates] of BONE_MAP) {
      const srcBone = srcByNorm[srcKey];
      const srcWorldRestInv = this._srcWorldRestInv[srcKey];
      if (!srcBone || !srcWorldRestInv) continue;
      let dstKey = null;
      let dstBone = null;
      for (const cand of dstCandidates) {
        if (dstByNorm[cand]) {
          dstKey = cand;
          dstBone = dstByNorm[cand];
          break;
        }
      }
      if (!dstBone) continue;

      const dstWorldRest = new THREE.Quaternion();
      dstBone.getWorldQuaternion(dstWorldRest);

      if (armTPoseFix[dstKey]) {
        dstWorldRest.premultiply(armTPoseFix[dstKey]);
      }

      this.pairs.push({
        srcBone,
        dstBone,
        srcWorldRestInv,
        dstWorldRest,
      });
    }

    this.dstPelvis = dstByNorm['pelvis'] || dstByNorm['hip'] || null;
    if (this.srcHips && this.dstPelvis) {
      const dv = new THREE.Vector3();
      this.dstPelvis.getWorldPosition(dv);
      this.dstPelvisRestPos.copy(this.dstPelvis.position);
      const ws = new THREE.Vector3();
      this.dstPelvis.parent?.getWorldScale(ws);
      this.dstPelvisWorldScale = ws.y > 1e-5 ? ws.y : 1.0;
      this.heightRatio = this.srcHipsRestY > 0.01 ? dv.y / this.srcHipsRestY : 1.0;
    }
  }

  _computeArmTPoseCorrections(dstBones) {
    const fixes = {};
    const alignSegment = (fromName, toName, targetAxis) => {
      const a = dstBones[fromName];
      const b = dstBones[toName];
      if (!a || !b) return null;
      const p0 = new THREE.Vector3();
      const p1 = new THREE.Vector3();
      a.getWorldPosition(p0);
      b.getWorldPosition(p1);
      const curDir = p1.sub(p0).normalize();
      if (curDir.lengthSq() < 0.01) return null;
      return new THREE.Quaternion().setFromUnitVectors(curDir, targetAxis);
    };

    // Align UpperArm and LowerArm segments INDEPENDENTLY to Mixamo T-pose (+X left, -X right).
    // This cleanly uncrosses rigs whose bind pose has bent elbows (like PSX Male Pack).
    const lUpper = dstBones['upperarmleft'] ? 'upperarmleft' : 'upperarml';
    const lLower = dstBones['forearmleft'] ? 'forearmleft' : 'lowerarml';
    const lHand = dstBones['handleft'] ? 'handleft' : 'handl';
    const rUpper = dstBones['upperarmright'] ? 'upperarmright' : 'upperarmr';
    const rLower = dstBones['forearmright'] ? 'forearmright' : 'lowerarmr';
    const rHand = dstBones['handright'] ? 'handright' : 'handr';

    const leftAxis = new THREE.Vector3(1, 0, 0);
    const rightAxis = new THREE.Vector3(-1, 0, 0);

    const qLU = alignSegment(lUpper, lLower, leftAxis);
    const qLL = alignSegment(lLower, lHand, leftAxis) || qLU;
    if (qLU) fixes[lUpper] = qLU;
    if (qLL) {
      for (const n of [lLower, lHand, 'thumb01l', 'thumb02l', 'fmiddle01l']) {
        fixes[n] = qLL.clone();
      }
    }

    const qRU = alignSegment(rUpper, rLower, rightAxis);
    const qRL = alignSegment(rLower, rHand, rightAxis) || qRU;
    if (qRU) fixes[rUpper] = qRU;
    if (qRL) {
      for (const n of [rLower, rHand, 'thumb01r', 'thumb02r', 'fmiddle01r']) {
        fixes[n] = qRL.clone();
      }
    }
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

  applyAPose(dstRoot) {
    if (!this.pairs.length) return;
    dstRoot.updateMatrixWorld(true);
    if (this.dstPelvis) {
      this.dstPelvis.position.copy(this.dstPelvisRestPos);
    }

    // Target world rotation from Mixamo T-pose:
    // Left arm rotates down -66 deg around Z (24 deg out from straight down);
    // Right arm rotates down +66 deg around Z (-24 deg out from straight down).
    const qLeftAPose = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), (-66 * Math.PI) / 180);
    const qRightAPose = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), (66 * Math.PI) / 180);
    const qIdent = new THREE.Quaternion();

    for (const pair of this.pairs) {
      const n = normBoneName(pair.dstBone.name);
      let qDelta = qIdent;
      if (n.includes('arml') || n.includes('armleft') || n.includes('handl') || n.includes('handleft') || n.endsWith('01l') || n.endsWith('02l')) {
        qDelta = qLeftAPose;
      } else if (n.includes('armr') || n.includes('armright') || n.includes('handr') || n.includes('handright') || n.endsWith('01r') || n.endsWith('02r')) {
        qDelta = qRightAPose;
      }
      this._qDstTarget.copy(qDelta).multiply(pair.dstWorldRest);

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
