const fs = require('node:fs');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const source = fs.readFileSync('frontend/app.js', 'utf8');
const html = fs.readFileSync('frontend/index.html', 'utf8');
const elements = {};
function $(id) {
  assert.ok(html.includes('id="' + id + '"'), id);
  return elements[id] ??= { addEventListener(event, callback) { this[event] = callback; } };
}
let bakes = 0;
const context = { $, refreshRanges() {}, scheduleBake() { bakes++; }, updateViewportResolution() {}, updatePSXShaderUniforms() {} };
vm.runInNewContext(source.slice(source.indexOf('function applySavedStyleControls'), source.indexOf('async function loadScanFromGallery')) +
  source.slice(source.indexOf('const eraPresets'), source.indexOf('// Animation & Camera Presets')), context);
for (const [key, size, bits, jitter, affine] of [['crisp',256,8,0,false], ['hero',256,5,40,true], ['classic',128,5,200,true]]) {
  assert.ok(html.includes('data-era="' + key + '"'));
  context.applyEra(key);
  assert.equal($('selTexRes').value, String(size));
  assert.equal($('selColorBits').value, String(bits));
  assert.equal($('rngJitter').value, String(jitter));
  assert.equal($('chkAffine').checked, affine);
}
assert.equal(bakes, 3);
