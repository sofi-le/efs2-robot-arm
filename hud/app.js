// Arm HUD simulator: keyboard-driven 3D mockup built from the real STLs,
// placed with tools/register_parts.py, with collision checks and part tools.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import { acceleratedRaycast } from 'three-mesh-bvh';
import { Collider, volumeCm3 } from './collision.js';
import { solve as ikSolve } from './ik.js';
import { PIV, BENCH_Z, TIP_X, GRIP_OPEN_DEG, GRIP_CLOSED_DEG, MEMBERS, JOINTS, LIMIT_MARGIN, DEFAULT_LIMITS } from './arm-data.js';

const PAGE = document.body.dataset.page || 'sim';   // 'sim' or 'test'

// ------------------------------------------------------------------ joints --
// Joint list, geometry and default limits live in arm-data.js (shared with the dimensions page).
// The test page keeps its own limits, so trying a modified part never changes
// the simulator's.
const LIMITS_KEY = PAGE === 'test' ? 'arm-sim-limits-test-v1' : 'arm-sim-limits-v1';
let savedLimits = {};
try { savedLimits = JSON.parse(localStorage.getItem(LIMITS_KEY) || '{}'); } catch { savedLimits = {}; }
for (const j of JOINTS) {
  j.min = j.grip ? 0 : -j.range / 2;
  j.max = j.grip ? j.range : j.range / 2;
  [j.lo, j.hi] = savedLimits[j.id] || DEFAULT_LIMITS[j.id];
  j.home = 0;
  j.cur = j.tgt = j.home;
  j.moving = false;
  j.atLimit = false;
}
const J = Object.fromEntries(JOINTS.map(j => [j.id, j]));
const fingerDeg = s => GRIP_OPEN_DEG + (s / 270) * (GRIP_CLOSED_DEG - GRIP_OPEN_DEG);
const D2R = Math.PI / 180;

// ------------------------------------------------------------------- scene --
const cv = document.getElementById('cv');
const renderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 5, 10000);
const controls = new OrbitControls(camera, cv);
controls.enableDamping = true;
const HOME_CAM = { pos: new THREE.Vector3(430, 330, 780), tgt: new THREE.Vector3(150, 60, 0) };
const resetView = () => { camera.position.copy(HOME_CAM.pos); controls.target.copy(HOME_CAM.tgt); };
resetView();

scene.add(new THREE.HemisphereLight(0xffffff, 0x2a2d30, 1.1));
const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(400, 800, 600); scene.add(key);
const rim = new THREE.DirectionalLight(0xffffff, 0.45); rim.position.set(-600, 300, -500); scene.add(rim);

const grid = new THREE.GridHelper(1400, 28, 0x3a3f45, 0x262a2e);
grid.position.y = BENCH_Z; scene.add(grid);
const benchMat = new THREE.MeshBasicMaterial({ color: 0x181b1e, transparent: true, opacity: 0.6 });
const bench = new THREE.Mesh(new THREE.CircleGeometry(700, 64), benchMat);
bench.rotation.x = -Math.PI / 2; bench.position.y = BENCH_Z - 0.5; scene.add(bench);

const root = new THREE.Group();            // assembly frame: z up
root.rotation.x = -Math.PI / 2;
scene.add(root);

function makeJoint(parent, pivot) {
  const outer = new THREE.Group(), inner = new THREE.Group();
  outer.position.set(...pivot);
  inner.position.set(-pivot[0], -pivot[1], -pivot[2]);
  outer.add(inner); parent.add(outer);
  return { outer, inner };
}
const G = {};
G.base = makeJoint(root, PIV.base);
G.shoulder = makeJoint(G.base.inner, PIV.shoulder);
G.elbow = makeJoint(G.shoulder.inner, PIV.elbow);
G.wrist = makeJoint(G.elbow.inner, PIV.wrist);
G.roll = makeJoint(G.wrist.inner, PIV.roll);
const tipMarker = new THREE.Object3D();
tipMarker.position.set(TIP_X - 25, 0, PIV.roll[2]);   // between the finger pads
G.roll.inner.add(tipMarker);

// ------------------------------------------------------------------ colours --
// The guide uses two greens for alternating printed parts; show them as the
// planned forest green / white PETG.
const PRINT_COLORS = { '#00ae42': '#2b5f43', '#0a8a3a': '#e4e6e1' };
const meshes = {};          // name -> mesh
const groupOf = {};         // name -> joint id or 'fixed'
for (const [jid, names] of Object.entries(MEMBERS)) for (const n of names) groupOf[n] = jid;

const MODIFIED_COLOR = '#e3b04b';
function applyTheme() {
  for (const m of Object.values(meshes)) {
    const base = m.userData.color;
    m.material.color.set(m.userData.modified ? MODIFIED_COLOR : (PRINT_COLORS[base] || base));
  }
}

// ------------------------------------------------------------------ loading --
const loadMsg = document.getElementById('loadmsg');
const stlLoader = new STLLoader();
const stlCache = new Map();
const loadSTL = url => {
  if (!stlCache.has(url)) stlCache.set(url, stlLoader.loadAsync(url));
  return stlCache.get(url);
};
async function loadBin(url) {
  const buf = await (await fetch(url)).arrayBuffer();
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf), 3));
  g.computeVertexNormals();
  return g;
}

const fingerRig = {};       // '1'..'3' -> {pivot, axis, sign, joint, padHome}
let spoolJoint = null;

async function load() {
  const base = new URL('model/', location.href);
  const asm = await (await fetch(new URL('assembly.json', base))).json();
  let done = 0;
  const total = asm.parts.length;
  await Promise.all(asm.parts.map(async p => {
    const geo = p.stl ? await loadSTL(new URL(p.stl, base).href) : await loadBin(new URL(p.mesh, base).href);
    const mat = new THREE.MeshStandardMaterial({
      color: p.color, roughness: p.metal ? 0.3 : 0.55, metalness: p.metal ? 0.7 : 0.05,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.matrixAutoUpdate = false;
    if (p.matrix) mesh.matrix.set(...p.matrix);
    mesh.userData = { name: p.name, color: p.color, file: p.stl ? p.stl.split('/').pop() : null,
      explode: new THREE.Vector3(...(p.explode || [0, 0, 0])), base: mesh.matrix.clone() };
    meshes[p.name] = mesh;
    loadMsg.textContent = `Loading parts… ${++done}/${total}`;
  }));

  const boxOf = name => {
    const m = meshes[name];
    m.geometry.computeBoundingBox();
    return m.geometry.boundingBox.clone().applyMatrix4(m.matrix);
  };

  // Fingers: each pivots on its M3 pin in the palm.
  for (const [k, f] of Object.entries(asm.fingers)) {
    const jt = makeJoint(G.roll.inner, f.pivot);
    for (const n of [`finger_${k}`, `pad_plate_${k}`, `rocker_${k}`]) jt.inner.add(meshes[n]);
    fingerRig[k] = {
      pivot: new THREE.Vector3(...f.pivot), axis: new THREE.Vector3(...f.axis).normalize(),
      sign: f.close_sign, joint: jt, padHome: boxOf(`pad_plate_${k}`).getCenter(new THREE.Vector3()),
    };
  }
  // Spool turns on the hand servo shaft (axis along y).
  const sc = boxOf('spool').getCenter(new THREE.Vector3());
  spoolJoint = makeJoint(G.roll.inner, sc.toArray());
  spoolJoint.inner.add(meshes.spool);

  for (const [name, m] of Object.entries(meshes)) {
    if (m.parent) continue;
    const jid = groupOf[name];
    (jid ? G[jid === 'grip' ? 'roll' : jid].inner : root).add(m);
  }
  applyTheme();
  const nStl = asm.parts.filter(p => p.stl).length;
  loadMsg.hidden = true;
  for (const p of asm.parts) {
    if (!p.stl) continue;
    const file = p.stl.split('/').pop();
    const base = file.replace(/_x\d+\.stl$/i, '').replace(/\.stl$/i, '');
    (stlParts[base] ||= { file, meshes: [], volume: p.volume_cm3 }).meshes.push(meshes[p.name]);
  }
  setupCollisions();
  if (partsEl) buildPartsPanel();
  frameVisible();
}

// --------------------------------------------------------------- collisions --
const stlParts = {};        // STL base name ('palm') -> {file, meshes, volume}
let collider = null;
let hits = [];
let baseline = new Set();   // part pairs already overlapping in the assembled CAD
let homeOverlaps = [];
let collKey = '', collAt = 0, collMs = 0, collVersion = 0;
const pairKey = (a, b) => [a.userData.name, b.userData.name].sort().join('|');

function rigidGroup(name) {
  const m = /^(finger|pad_plate|rocker)_(\d)$/.exec(name);
  if (m) return `finger_${m[2]}`;
  if (name === 'spool') return 'spool';
  return groupOf[name] || 'fixed';
}

// Joint zones: contact this close to a joint axis is the joint itself
// (journal in bearing, horn on shaft, finger on pin) and is not a collision.
const zoneLines = {};
const _v = new THREE.Vector3(), _q = new THREE.Quaternion();
function axisLine(outer, localAxis, radius) {
  const p = root.worldToLocal(outer.getWorldPosition(new THREE.Vector3()));
  const rootQ = root.getWorldQuaternion(new THREE.Quaternion()).invert();
  const a = localAxis.clone().applyQuaternion(outer.getWorldQuaternion(_q)).applyQuaternion(rootQ).normalize();
  return { p, a, r: radius };
}
function updateZones() {
  zoneLines.shoulder = axisLine(G.shoulder.outer, new THREE.Vector3(0, 1, 0), 26);
  zoneLines.elbow = axisLine(G.elbow.outer, new THREE.Vector3(0, 1, 0), 26);
  zoneLines.wrist = axisLine(G.wrist.outer, new THREE.Vector3(0, 1, 0), 26);
  zoneLines.roll = axisLine(G.roll.outer, new THREE.Vector3(1, 0, 0), 32);
  for (const [k, f] of Object.entries(fingerRig)) zoneLines[`finger_${k}`] = axisLine(f.joint.outer, f.axis, 12);
  if (spoolJoint) zoneLines.spool = axisLine(spoolJoint.outer, new THREE.Vector3(0, 1, 0), 16);
}
const nearLine = (pt, l) => _v.copy(pt).sub(l.p).cross(l.a).length() < l.r;
const ZONES = {
  base: pt => Math.hypot(pt.x, pt.y) < 70 && pt.z < 85,      // slewing ring + base servo
  shoulder: pt => nearLine(pt, zoneLines.shoulder),
  elbow: pt => nearLine(pt, zoneLines.elbow),
  wrist: pt => nearLine(pt, zoneLines.wrist),
  roll: pt => nearLine(pt, zoneLines.roll),
  finger_1: pt => nearLine(pt, zoneLines.finger_1),
  finger_2: pt => nearLine(pt, zoneLines.finger_2),
  finger_3: pt => nearLine(pt, zoneLines.finger_3),
  spool: pt => nearLine(pt, zoneLines.spool),
};

// red contact markers
const markers = [];
const markerGeo = new THREE.SphereGeometry(4, 12, 8);
const markerMat = new THREE.MeshBasicMaterial({ color: 0xff3b2f, depthTest: false, transparent: true, opacity: 0.9 });
for (let i = 0; i < 24; i++) {
  const s = new THREE.Mesh(markerGeo, markerMat);
  s.renderOrder = 10; s.visible = false; root.add(s); markers.push(s);
}

function runCheck(opts) {
  root.updateMatrixWorld(true);
  updateZones();
  return collider.check(opts);
}

function setupCollisions() {
  collider = new Collider(root, ZONES);
  // Slewing-ring balls and cages live inside the bearing; they can't clash with anything printed.
  const SKIP = /^(balls_|ball_cage_)/;
  for (const [name, m] of Object.entries(meshes)) if (!SKIP.test(name)) collider.add(m, rigidGroup(name));
  // Baseline: the assembled pose exactly as drawn in CAD (fingers at 0°).
  const saved = JOINTS.map(j => j.cur);
  for (const j of JOINTS) j.cur = j.grip ? -GRIP_OPEN_DEG / (GRIP_CLOSED_DEG - GRIP_OPEN_DEG) * 270 : 0;
  applyPose();
  homeOverlaps = runCheck();
  baseline = new Set(homeOverlaps.map(h => pairKey(h.a, h.b)));
  JOINTS.forEach((j, i) => { j.cur = saved[i]; });
  applyPose();
  collKey = '';
}

const isMod = m => !!m.userData.modified;
function maybeCheckCollisions(now) {
  if (!collider || explodeK > 0) return;
  const key = JOINTS.map(j => j.cur.toFixed(1)).join() + '|' + collVersion;
  if (key === collKey || now - collAt < 120) return;
  collKey = key; collAt = now;
  const t = performance.now();
  hits = runCheck({ skipPair: (a, b) => baseline.has(pairKey(a, b)) && !isMod(a) && !isMod(b) });
  collMs = performance.now() - t;
  renderCollisions();
}

const pretty = n => n.replace(/_/g, ' ');
const SECTION = { fixed: 'base stand', base: 'turret', shoulder: 'upper arm', elbow: 'forearm', wrist: 'wrist',
  roll: 'hand', finger_1: 'finger 1', finger_2: 'finger 2', finger_3: 'finger 3', spool: 'spool' };
const ORDER = Object.keys(SECTION);
const collEl = document.getElementById('coll');
let hoverPair = null;
// One row per pair of arm sections, listing the parts involved on each side.
function collGroups(list) {
  const groups = new Map();
  for (const h of list) {
    const [g1, g2] = ORDER.indexOf(h.ga) > ORDER.indexOf(h.gb) ? [h.ga, h.gb] : [h.gb, h.ga];
    const [m1, m2] = g1 === h.ga ? [h.a, h.b] : [h.b, h.a];
    const k = `${g1}|${g2}`;
    if (!groups.has(k)) groups.set(k, { g1, g2, p1: new Set(), p2: new Set(), mod: false });
    const e = groups.get(k);
    e.p1.add(m1.userData.name); e.p2.add(m2.userData.name);
    e.mod ||= isMod(m1) || isMod(m2);
  }
  return [...groups.values()].map(e => `<li data-parts="${[...e.p1, ...e.p2].join(',')}">
    <b>${SECTION[e.g1]}</b> hits <b>${SECTION[e.g2]}</b>${e.mod ? ' <span class="j">(modified part involved)</span>' : ''}
    <span class="j">${[...e.p1].map(pretty).join(', ')}<br>vs ${[...e.p2].map(pretty).join(', ')}</span></li>`).join('');
}
function renderCollisions() {
  const live = hits.length
    ? `<ul>${collGroups(hits)}</ul>`
    : '<p class="ok">No parts colliding in this pose.</p>';
  const home = homeOverlaps.length
    ? `<details><summary>Already overlapping in the assembled CAD (not flagged while moving)</summary>
       <ul>${collGroups(homeOverlaps)}</ul></details>` : '';
  collEl.innerHTML = live + home;
  markers.forEach((m, i) => {
    m.visible = i < hits.length;
    if (m.visible) m.position.copy(hits[i].point);
  });
  highlight();
}
collEl.addEventListener('mouseover', e => {
  const li = e.target.closest('li');
  hoverPair = li ? li.dataset.parts.split(',') : null;
  highlight();
});
collEl.addEventListener('mouseleave', () => { hoverPair = null; highlight(); });

// --------------------------------------------------------------- kinematics --
function applyPose() {
  G.base.outer.quaternion.setFromAxisAngle(new THREE.Vector3(0, 0, 1), J.base.cur * D2R);
  const pitch = new THREE.Vector3(0, -1, 0);           // + = counter-clockwise in side view (up)
  G.shoulder.outer.quaternion.setFromAxisAngle(pitch, J.shoulder.cur * D2R);
  G.elbow.outer.quaternion.setFromAxisAngle(pitch, J.elbow.cur * D2R);
  G.wrist.outer.quaternion.setFromAxisAngle(pitch, J.wrist.cur * D2R);
  G.roll.outer.quaternion.setFromAxisAngle(new THREE.Vector3(1, 0, 0), J.roll.cur * D2R);
  const fd = fingerDeg(J.grip.cur);
  for (const f of Object.values(fingerRig)) f.joint.outer.quaternion.setFromAxisAngle(f.axis, f.sign * fd * D2R);
  if (spoolJoint) spoolJoint.outer.quaternion.setFromAxisAngle(new THREE.Vector3(0, 1, 0), (J.grip.cur - 135) * D2R);
}

// Finger pad position in the hand frame: x along the hand, r = distance from
// the roll axis. All three fingers are symmetric, so finger 3 stands for all.
function padLocal() {
  const f = fingerRig['3'];
  if (!f) return { x: 425, r: 42 };
  const v = f.padHome.clone().sub(f.pivot).applyAxisAngle(f.axis, f.sign * fingerDeg(J.grip.cur) * D2R).add(f.pivot);
  return { x: v.x, r: Math.hypot(v.y - PIV.roll[1], v.z - PIV.roll[2]) };
}
const gripOpening = () => 2 * padLocal().r;   // pad-to-pad diameter

// ---------------------------------------------------------------- warnings --
const warnEl = document.getElementById('warn');
const tmpBox = new THREE.Box3();
// Lowest point of the moving arm vs the bench. Fast boxes first, exact
// vertices only for the parts whose box reaches the bench.
const _pb = new THREE.Box3();
function belowBench() {
  let hit = false;
  G.shoulder.outer.traverse(o => {
    if (hit || !o.isMesh) return;
    _pb.setFromObject(o);
    if (_pb.min.y < BENCH_Z + 1 && _pb.setFromObject(o, true).min.y < BENCH_Z + 1) hit = true;
  });
  return hit;
}
function checkClearance() {
  if (!meshes.palm) return null;
  const msgs = [];
  if (hits.length) msgs.push(`${hits.length} part collision${hits.length > 1 ? 's' : ''}`);
  if (belowBench()) msgs.push('arm below the bench');
  return msgs.length ? ['bad', msgs.join(' · ')] : null;
}

// ---------------------------------------------------------------------- UI --
const jointsEl = document.getElementById('joints');
let selected = 'base';
for (const j of JOINTS) {
  const el = document.createElement('div');
  el.className = 'joint';
  el.dataset.id = j.id;
  el.innerHTML = `
    <div class="jhead"><span class="jname">${j.name}</span><b class="jang" data-f="ang"></b></div>
    <div class="jnote">${j.note}</div>
    <div class="jkeys"><kbd>${j.keys[0].toUpperCase()}</kbd> ${j.dir[0]}<kbd>${j.keys[1].toUpperCase()}</kbd> ${j.dir[1]}</div>
    <input type="range" min="${j.min}" max="${j.max}" step="0.5" value="${j.cur}"
      aria-label="${j.name} ${j.grip ? 'servo angle' : 'angle'}">
    <div class="band" aria-hidden="true"><span></span></div>
    <div class="jlim">
      <label>Limits <input type="number" data-l="lo" step="1" min="${j.min}" max="${j.max}" aria-label="${j.name} lower limit"></label>
      <label>to <input type="number" data-l="hi" step="1" min="${j.min}" max="${j.max}" aria-label="${j.name} upper limit"></label>
      <span class="dim">${j.grip ? '° of travel' : '° from home'}</span>
      <button data-a="measure" title="Sweep this joint from the current pose until parts collide">Measure</button>
    </div>
    <div class="jmsg dim" hidden></div>`;
  el.addEventListener('click', () => select(j.id));
  const input = el.querySelector('input[type=range]');
  input.addEventListener('input', () => { j.tgt = clampLim(j, +input.value); select(j.id); });
  for (const box of el.querySelectorAll('input[type=number]')) {
    box.addEventListener('change', () => setLimit(j, box.dataset.l, +box.value));
  }
  el.querySelector('[data-a=measure]').addEventListener('click', e => { e.stopPropagation(); measureJoint(j); });
  j.el = el; j.input = input;
  jointsEl.append(el);
  renderLimits(j);
}

// ------------------------------------------------------------------ limits --
const clampLim = (j, v) => Math.min(j.hi, Math.max(j.lo, v));
function saveLimits() {
  localStorage.setItem(LIMITS_KEY, JSON.stringify(Object.fromEntries(JOINTS.map(j => [j.id, [j.lo, j.hi]]))));
}
function setLimit(j, which, v, quiet) {
  if (!Number.isFinite(v)) { renderLimits(j); return; }
  v = Math.min(j.max, Math.max(j.min, Math.round(v * 10) / 10));
  if (which === 'lo') j.lo = Math.min(v, j.hi); else j.hi = Math.max(v, j.lo);
  j.tgt = clampLim(j, j.tgt);
  saveLimits();
  renderLimits(j);
}
function renderLimits(j) {
  j.el.querySelector('[data-l=lo]').value = j.lo;
  j.el.querySelector('[data-l=hi]').value = j.hi;
  const span = j.max - j.min;
  const band = j.el.querySelector('.band span');
  band.style.left = `${((j.lo - j.min) / span) * 100}%`;
  band.style.width = `${((j.hi - j.lo) / span) * 100}%`;
}
function jointMsg(j, text) {
  const m = j.el.querySelector('.jmsg');
  m.hidden = !text; m.textContent = text || '';
}
const fmtJ = (j, v) => (j.grip ? `${v.toFixed(0)}°` : `${v >= 0 ? '+' : ''}${v.toFixed(0)}°`);

// Part-on-part collision at a pose, without moving the displayed arm. The
// bench is left out on purpose: reaching down to the table is a pose
// question, not a joint limit (it stays a live warning instead).
function collidesAt(pose) {
  const saved = JOINTS.map(j => j.cur);
  for (const j of JOINTS) j.cur = pose[j.id];
  applyPose();
  const h = runCheck({ skipPair: (a, b) => baseline.has(pairKey(a, b)) && !isMod(a) && !isMod(b) });
  JOINTS.forEach((j, i) => { j.cur = saved[i]; });
  applyPose();
  return h.length ? h : null;
}
const describeHit = h => `${pretty(h[0].a.userData.name)} hits ${pretty(h[0].b.userData.name)}`;

// Sweep one joint in 1° steps both ways from `pose` until something collides,
// then set its limits LIMIT_MARGIN inside the clear range.
async function measureJoint(j, pose) {
  if (!collider) return;
  if (explodeK > 0) { jointMsg(j, 'Close the exploded view first.'); return; }
  pose ||= Object.fromEntries(JOINTS.map(x => [x.id, x.cur]));
  const start = pose[j.id];
  const startHit = collidesAt(pose);
  if (startHit) { jointMsg(j, `Already colliding in this pose (${describeHit(startHit)}). Move clear first.`); return; }
  jointMsg(j, 'Measuring…');
  const out = {};
  for (const dir of [-1, 1]) {
    let a = start, stop = null, n = 0;
    for (;;) {
      const next = a + dir;
      if (dir > 0 ? next > j.max : next < j.min) break;
      const h = collidesAt({ ...pose, [j.id]: next });
      if (h) { stop = h; break; }
      a = next;
      if (++n % 10 === 0) await new Promise(r => setTimeout(r));   // keep the page responsive
    }
    out[dir] = { free: a, stop };
  }
  j.lo = out[-1].stop ? Math.min(start, out[-1].free + LIMIT_MARGIN) : j.min;
  j.hi = out[1].stop ? Math.max(start, out[1].free - LIMIT_MARGIN) : j.max;
  j.tgt = clampLim(j, j.tgt);
  saveLimits();
  renderLimits(j);
  const end = o => (o.stop ? `${fmtJ(j, o.free)} (${describeHit(o.stop)})` : `${fmtJ(j, o.free)} (servo end)`);
  jointMsg(j, `Clear from ${end(out[-1])} to ${end(out[1])}. Limits set ${LIMIT_MARGIN}° inside.`);
}

document.getElementById('measureAll').addEventListener('click', async e => {
  const btn = e.currentTarget;
  btn.disabled = true;
  const home = Object.fromEntries(JOINTS.map(j => [j.id, j.home]));
  for (const j of JOINTS) await measureJoint(j, home);
  btn.disabled = false;
});
document.getElementById('resetLimits').addEventListener('click', () => {
  localStorage.removeItem(LIMITS_KEY);
  for (const j of JOINTS) { [j.lo, j.hi] = DEFAULT_LIMITS[j.id]; j.tgt = clampLim(j, j.tgt); renderLimits(j); jointMsg(j, ''); }
});

function select(id) {
  selected = id;
  for (const j of JOINTS) j.el.classList.toggle('sel', j.id === id);
  highlight();
}
function highlight() {
  const hit = new Set();
  for (const h of (typeof hits !== 'undefined' ? hits : [])) { hit.add(h.a); hit.add(h.b); }
  const hov = typeof hoverPair !== 'undefined' ? hoverPair : null;
  for (const [name, m] of Object.entries(meshes)) {
    let c = groupOf[name] === selected ? 0x113d26 : 0x000000;
    if (hit.has(m)) c = 0x8a1a12;
    if (hov && hov.includes(name)) c = 0x8a6a00;
    m.material.emissive.setHex(c);
  }
}
select('base');

function renderJointRows() {
  for (const j of JOINTS) {
    j.el.querySelector('[data-f=ang]').textContent = j.grip
      ? `${Math.round((j.cur / j.range) * 100)}% closed`
      : Math.abs(j.cur) < 0.05 ? '0° (home)'
        : `${j.cur > 0 ? '+' : ''}${j.cur.toFixed(1)}° ${j.cur > 0 ? j.dir[0] : j.dir[1]}`;
    j.el.querySelector('[data-f=ang]').classList.toggle('limit', j.atLimit);
    if (j.grip) j.el.querySelector('.jnote').textContent = `${j.note} · fits objects up to Ø${gripOpening().toFixed(0)} mm`;
    j.el.classList.toggle('moving', j.moving);
    if (document.activeElement !== j.input) j.input.value = j.tgt;
  }
}

// Short message at the bottom of the 3D view (drop results, errors).
const toastEl = document.getElementById('toast');
let toastTimer = 0;
function notify(text) {
  toastEl.textContent = text;
  toastEl.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toastEl.hidden = true; }, 4000);
}

// Keys panel
const keysEl = document.getElementById('keys');
keysEl.innerHTML = `<table>
  ${JOINTS.map(j => `<tr><td>${j.name}</td><td><kbd>${j.keys[0].toUpperCase()}</kbd> ${j.dir[0]} · <kbd>${j.keys[1].toUpperCase()}</kbd> ${j.dir[1]}</td></tr>`).join('')}
  <tr><td>Select joint</td><td><kbd>1</kbd>–<kbd>6</kbd></td></tr>
  <tr><td>Move selected</td><td><kbd>↑</kbd><kbd>↓</kbd> or <kbd>←</kbd><kbd>→</kbd></td></tr>
  <tr><td>Fine control</td><td>hold <kbd>Shift</kbd></td></tr>
  <tr><td>Open / close hand</td><td><kbd>Space</kbd></td></tr>
  <tr><td>All joints home</td><td><kbd>0</kbd></td></tr>
  <tr><td>Pick a joint</td><td>click its part in 3D</td></tr>
  <tr><td>Turn / zoom / pan 3D</td><td>drag / scroll / right-drag</td></tr>
  <tr><td>This panel</td><td><kbd>?</kbd></td></tr></table>`;
const helpBtn = document.getElementById('help');
const toggleKeys = () => { keysEl.hidden = !keysEl.hidden; helpBtn.setAttribute('aria-expanded', !keysEl.hidden); };
helpBtn.onclick = toggleKeys;
// Reset view frames whatever is visible (the whole arm, or just the parts left after hiding).
function frameVisible() {
  const shown = Object.values(meshes).filter(m => m.visible);
  if (!shown.length) { resetView(); return; }
  const box = new THREE.Box3();
  for (const m of shown) box.union(new THREE.Box3().setFromObject(m));
  const c = box.getCenter(new THREE.Vector3());
  const r = Math.max(60, box.getSize(new THREE.Vector3()).length() / 2);
  const dir = HOME_CAM.pos.clone().sub(HOME_CAM.tgt).normalize();
  const dist = r / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 0.8;
  camera.position.copy(c).addScaledVector(dir, dist);
  controls.target.copy(c);
}
document.getElementById('view').onclick = frameVisible;
function goHome() { for (const j of JOINTS) j.tgt = clampLim(j, j.home); }
document.getElementById('home').onclick = goHome;

// First-visit hint
const hintEl = document.getElementById('hint');
const HINT_KEY = 'arm-sim-hint-seen';
if (hintEl) hintEl.hidden = !!localStorage.getItem(HINT_KEY);
const dismissHint = () => { if (hintEl) hintEl.hidden = true; localStorage.setItem(HINT_KEY, '1'); };
document.getElementById('hintOk')?.addEventListener('click', dismissHint);

const held = new Set();
let shift = false;
addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  shift = e.shiftKey;
  const k = e.key.toLowerCase();
  if (e.target instanceof HTMLInputElement && e.target.type !== 'range') return;   // typing a limit
  const inRange = e.target instanceof HTMLInputElement;
  if (/^[1-6]$/.test(k)) { select(JOINTS[+k - 1].id); return; }
  if (k === '0') { goHome(); return; }
  if (k === ' ') {
    e.preventDefault();
    J.grip.tgt = J.grip.tgt > (J.grip.lo + J.grip.hi) / 2 ? J.grip.lo : J.grip.hi;
    select('grip');
    return;
  }
  if (k === '?' || k === '/') { toggleKeys(); return; }
  if (k.startsWith('arrow')) { if (inRange) return; e.preventDefault(); }
  held.add(k);
  if (JOINTS.some(j => j.keys.includes(k))) dismissHint();
});
addEventListener('keyup', e => { shift = e.shiftKey; held.delete(e.key.toLowerCase()); });
addEventListener('blur', () => held.clear());

function step(dt) {
  for (const j of JOINTS) {
    let dir = (held.has(j.keys[0]) ? 1 : 0) - (held.has(j.keys[1]) ? 1 : 0);
    if (j.id === selected) dir += (held.has('arrowup') || held.has('arrowright') ? 1 : 0)
      - (held.has('arrowdown') || held.has('arrowleft') ? 1 : 0);
    const keySpeed = (j.grip ? 150 : 60) * (shift ? 0.25 : 1);       // deg/s while a key is held
    if (dir) {
      const want = j.tgt + dir * keySpeed * dt;
      j.tgt = clampLim(j, want);
      j.atLimit = want !== j.tgt;
      if (j.id !== selected && dir) select(j.id);
    } else j.atLimit = false;
    // Servo follows the target at a realistic speed (~0.17 s / 60° unloaded, slower here).
    const maxStep = 200 * dt;
    const d = j.tgt - j.cur;
    j.cur += Math.abs(d) <= maxStep ? d : Math.sign(d) * maxStep;
    const moving = Math.abs(j.tgt - j.cur) > 1e-3 || !!dir;
    j.moving = moving;
  }
}

// ------------------------------------------------------------- readout ----
const readout = document.getElementById('readout');
const tipW = new THREE.Vector3();
function renderReadout() {
  tipMarker.getWorldPosition(tipW);
  const p = root.worldToLocal(tipW.clone());
  readout.textContent =
`Hand at  x ${p.x.toFixed(0)}  y ${p.y.toFixed(0)}  z ${p.z.toFixed(0)} mm
Reach ${Math.hypot(p.x, p.y).toFixed(0)} mm · ${(p.z - BENCH_Z).toFixed(0)} mm above the bench`;
  const w = checkClearance();
  warnEl.hidden = !w;
  if (w) warnEl.textContent = `${w[1]} · see list →`;
}

// ------------------------------------------------- show / hide + explode --
// Parts can be hidden by section or one by one (Alt-click in 3D too). The
// exploded view spreads the *visible* parts away from their common centre, so
// hiding everything else and exploding shows how one area goes together.
// Hidden parts still count for collisions: hiding is only a view setting.
const PANEL_SECTIONS = [
  ['fixed', 'Base stand'], ['base', 'Turret'], ['shoulder', 'Upper arm'], ['elbow', 'Forearm'],
  ['wrist', 'Wrist'], ['roll', 'Hand'], ['fingers', 'Fingers'],
];
const panelSection = name => {
  const g = rigidGroup(name);
  return g.startsWith('finger') ? 'fingers' : g === 'spool' ? 'roll' : g;
};
const partsEl = document.getElementById('parts');
let explodeK = 0;
const explodeEl = document.getElementById('explode');

function homeCentre(m) {
  if (!m.userData.hc) {
    m.geometry.computeBoundingBox();
    m.userData.hc = m.geometry.boundingBox.getCenter(new THREE.Vector3()).applyMatrix4(m.userData.base);
  }
  return m.userData.hc;
}
function applyExplode() {
  const shown = Object.values(meshes).filter(m => m.visible);
  const c = new THREE.Vector3();
  for (const m of shown) c.add(homeCentre(m));
  if (shown.length) c.divideScalar(shown.length);
  for (const m of Object.values(meshes)) {
    m.matrix.copy(m.userData.base);
    if (explodeK > 0 && m.visible) {
      const d = homeCentre(m).clone().sub(c).multiplyScalar(explodeK * 1.5);
      m.matrix.elements[12] += d.x;
      m.matrix.elements[13] += d.y;
      m.matrix.elements[14] += d.z;
    }
    m.matrixWorldNeedsUpdate = true;
  }
  collKey = '';
  if (explodeK > 0) {
    hits = [];
    for (const mk of markers) mk.visible = false;
    highlight();
    collEl.innerHTML = '<p class="dim">Paused while the exploded view is open.</p>';
  }
}
explodeEl.addEventListener('input', () => { explodeK = +explodeEl.value; applyExplode(); });

function setVisible(names, on) {
  for (const n of names) if (meshes[n]) meshes[n].visible = on;
  renderParts();
  if (explodeK > 0) applyExplode();
}
function buildPartsPanel() {
  const bySec = Object.fromEntries(PANEL_SECTIONS.map(([k]) => [k, []]));
  for (const name of Object.keys(meshes).sort()) bySec[panelSection(name)]?.push(name);
  partsEl.innerHTML = PANEL_SECTIONS.map(([k, label]) => `
    <details data-sec="${k}">
      <summary>
        <input type="checkbox" data-sec="${k}" aria-label="Show ${label}">
        <span class="secname">${label}</span>
        <span class="count" data-count="${k}"></span>
        <button class="only" data-only="${k}" title="Show only ${label}">Only</button>
      </summary>
      <div class="plist">
      ${bySec[k].map(n => `<div class="part" data-name="${n}">
        <input type="checkbox" data-part="${n}" aria-label="Show ${pretty(n)}">
        <button class="pname" data-focus="${n}" title="Show only this part">${pretty(n)}</button>
        <span class="src">${meshes[n].userData.file ? 'printed' : 'bought'}</span></div>`).join('')}
      </div>
    </details>`).join('');
  partsEl.addEventListener('click', e => {
    if (e.target.matches('summary input')) e.stopPropagation();           // tick without opening
    const focus = e.target.dataset.focus;
    if (focus) {                     // click a part name: show just that part, zoomed in
      setVisible(Object.keys(meshes), false);
      setVisible([focus], true);
      frameVisible();
      for (const r of partsEl.querySelectorAll('.part')) r.classList.toggle('focused', r.dataset.name === focus);
      return;
    }
    const only = e.target.dataset.only;
    if (only) {
      e.preventDefault();
      setVisible(Object.keys(meshes), false);
      setVisible(bySec[only], true);
      frameVisible();
    }
  });
  partsEl.addEventListener('change', e => {
    const t = e.target;
    if (t.dataset.part) setVisible([t.dataset.part], t.checked);
    if (t.dataset.sec) setVisible(bySec[t.dataset.sec], t.checked);
  });
  // hovering a name lights the part up in 3D
  partsEl.addEventListener('mouseover', e => {
    const row = e.target.closest('.part');
    hoverPair = row ? [row.dataset.name] : null;
    highlight();
  });
  partsEl.addEventListener('mouseleave', () => { hoverPair = null; highlight(); });
  document.getElementById('partSearch').addEventListener('input', e => {
    const q = e.target.value.trim().toLowerCase().replace(/\s+/g, '_');
    for (const d of partsEl.querySelectorAll('details')) {
      let any = false;
      for (const row of d.querySelectorAll('.part')) {
        const hit = !q || row.dataset.name.includes(q);
        row.hidden = !hit; any ||= hit;
      }
      d.hidden = !any;
      if (q) d.open = any;
    }
  });
  partsEl.bySec = bySec;
  renderParts();
}
function renderParts() {
  if (!partsEl?.bySec) return;
  for (const box of partsEl.querySelectorAll('input[data-part]')) box.checked = meshes[box.dataset.part].visible;
  for (const [k, names] of Object.entries(partsEl.bySec)) {
    const box = partsEl.querySelector(`input[data-sec="${k}"]`);
    const on = names.filter(n => meshes[n].visible).length;
    box.checked = on === names.length;
    box.indeterminate = on > 0 && on < names.length;
    partsEl.querySelector(`[data-count="${k}"]`).textContent = on === names.length ? `${names.length}` : `${on} / ${names.length}`;
  }
  const hidden = Object.values(meshes).filter(m => !m.visible).length;
  document.getElementById('hiddenCount').textContent = hidden ? `${hidden} hidden` : 'all shown';
}
document.getElementById('showAll')?.addEventListener('click', () => {
  setVisible(Object.keys(meshes), true);
  for (const r of partsEl.querySelectorAll('.part.focused')) r.classList.remove('focused');
  frameVisible();
});
document.getElementById('isolate')?.addEventListener('click', () => {
  const keep = Object.keys(meshes).filter(n => groupOf[n] === selected);
  setVisible(Object.keys(meshes), false);
  setVisible(keep, true);
  frameVisible();
});

// ------------------------------------------------------ part name on hover --
THREE.Mesh.prototype.raycast = acceleratedRaycast;
const raycaster = new THREE.Raycaster();
raycaster.firstHitOnly = true;
const tipEl = document.getElementById('tip');
const SECTION_OF = name => SECTION[rigidGroup(name)];
let hoverAt = null;
cv.addEventListener('pointermove', e => { hoverAt = e; });
cv.addEventListener('pointerleave', () => { hoverAt = null; tipEl.hidden = true; });

// Click (not drag) a part to select the joint that moves it.
let downAt = null;
cv.addEventListener('pointerdown', e => { downAt = [e.clientX, e.clientY]; });
cv.addEventListener('pointerup', e => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4 || !collider) return;
  const r = cv.getBoundingClientRect();
  raycaster.setFromCamera({ x: (e.clientX - r.left) / r.width * 2 - 1, y: -(e.clientY - r.top) / r.height * 2 + 1 }, camera);
  if (e.shiftKey && ikForm) { pickOnBench(); return; }
  const hit = raycaster.intersectObjects(Object.values(meshes).filter(m => m.visible), false)[0];
  if (hit && e.altKey) { setVisible([hit.object.userData.name], false); tipEl.hidden = true; return; }
  const jid = hit && groupOf[hit.object.userData.name];
  if (jid) { select(jid); J[jid].el.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); }
});
// ------------------------------------------------------- reach a point ----
const ikForm = document.getElementById('ik');
const ikMsg = document.getElementById('ikMsg');
const ikMarker = new THREE.Mesh(new THREE.SphereGeometry(7, 20, 14),
  new THREE.MeshBasicMaterial({ color: 0xff5a36, depthTest: false, transparent: true, opacity: 0.9 }));
ikMarker.renderOrder = 10;
ikMarker.visible = false;
root.add(ikMarker);
const ikStem = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
  new THREE.LineBasicMaterial({ color: 0xff5a36 }));
ikStem.visible = false;
root.add(ikStem);              // line down to the bench, to show the height
const ikVal = id => document.getElementById(id).value.trim();

function ikGo() {
  const [x, y, z] = ['ikX', 'ikY', 'ikZ'].map(id => +ikVal(id));
  const pitch = ikVal('ikP') === '' ? null : +ikVal('ikP');
  ikMarker.position.set(x, y, z);
  ikMarker.visible = ikStem.visible = true;
  ikStem.geometry.setFromPoints([new THREE.Vector3(x, y, z), new THREE.Vector3(x, y, BENCH_Z)]);
  const limits = Object.fromEntries(JOINTS.map(j => [j.id, [j.lo, j.hi]]));
  const res = ikSolve(x, y, z, limits, pitch);
  ikMsg.classList.toggle('bad', !!res.error);
  ikMsg.classList.remove('dim');
  if (res.error) { ikMsg.textContent = `Can't reach (${x}, ${y}, ${z}): ${res.error}.`; return; }
  for (const [id, a] of Object.entries(res.angles)) J[id].tgt = a;
  const a = res.angles, f = v => v.toFixed(1);
  ikMsg.textContent = `hand ${res.pitch}° · base ${f(a.base)} · shoulder ${f(a.shoulder)} · ` +
    `elbow ${f(a.elbow)} · wrist ${f(a.wrist)}`;
}

function pickOnBench() {
  const hit = raycaster.intersectObject(bench, false)[0];
  if (!hit) return;
  const p = root.worldToLocal(hit.point.clone());
  document.getElementById('ikX').value = Math.round(p.x);
  document.getElementById('ikY').value = Math.round(p.y);
  ikGo();
}

ikForm?.addEventListener('submit', e => { e.preventDefault(); ikGo(); });
// pick.py prints a link ending in #reach=x,y,z to show its target here
function reachFromHash() {
  const m = location.hash.match(/reach=(-?[\d.]+),(-?[\d.]+),(-?[\d.]+)/);
  if (!m || !ikForm) return;
  ['ikX', 'ikY', 'ikZ'].forEach((id, i) => { document.getElementById(id).value = m[i + 1]; });
  ikGo();
}
addEventListener('hashchange', reachFromHash);
reachFromHash();

warnEl.addEventListener('click', () => collEl.scrollIntoView({ block: 'center', behavior: 'smooth' }));
function updateTip() {
  if (!hoverAt || !collider) return;
  const e = hoverAt; hoverAt = null;
  const r = cv.getBoundingClientRect();
  raycaster.setFromCamera({ x: (e.clientX - r.left) / r.width * 2 - 1, y: -(e.clientY - r.top) / r.height * 2 + 1 }, camera);
  const hit = raycaster.intersectObjects(Object.values(meshes).filter(m => m.visible), false)[0];
  if (!hit) { tipEl.hidden = true; return; }
  const u = hit.object.userData;
  tipEl.hidden = false;
  tipEl.style.left = `${e.clientX - r.left}px`;
  tipEl.style.top = `${e.clientY - r.top}px`;
  tipEl.innerHTML = `<b></b><span class="dim"></span>`;
  tipEl.querySelector('b').textContent = pretty(u.name);
  tipEl.querySelector('.dim').textContent =
    `${u.modified ? `modified: ${u.modified}` : (u.file || 'bought part')} · moves with: ${SECTION_OF(u.name)}`;
}

// ------------------------------------------------- modified STL drop-in ----
// A teammate drops an STL exported from CAD; it replaces every copy of that
// part (e.g. all three fingers), keeping the original's placement, so it has to
// be exported in the same position/orientation as the original file.
const PETG_G_PER_CM3 = 1.27, PRINT_FILL = 0.5;   // rough: walls + ~20-40% infill
const modsEl = document.getElementById('mods');
const pickEl = document.getElementById('pick');
const dropEl = document.getElementById('drop');

function matchBase(fileName) {
  let n = fileName.toLowerCase().replace(/\.stl$/, '').replace(/\s*\(\d+\)$/, '')
    .replace(/[\s_-]*(copy|v\d+|rev\s*\d+|final|new)$/g, '').trim().replace(/\s+/g, '_');
  n = n.replace(/_x\d+$/, '');
  if (stlParts[n]) return n;
  const found = Object.keys(stlParts).filter(b => n.includes(b)).sort((a, b) => b.length - a.length);
  return found[0] || null;
}

async function handleFiles(files) {
  for (const f of files) {
    if (!/\.stl$/i.test(f.name)) { notify(`${f.name} is not an STL file.`); continue; }
    let geo;
    try { geo = stlLoader.parse(await f.arrayBuffer()); } catch (e) {
      notify(`Couldn't read ${f.name}.`); continue;
    }
    const base = matchBase(f.name);
    if (base) applyModified(base, geo, f.name); else askWhichPart(geo, f.name);
  }
}

function askWhichPart(geo, fileName) {
  pickEl.hidden = false;
  pickEl.innerHTML = `Which part does <b></b> replace?
    <select>${Object.keys(stlParts).sort().map(b => `<option value="${b}">${pretty(b)}</option>`).join('')}</select>
    <button data-a="use">Use it</button> <button data-a="cancel">Cancel</button>`;
  pickEl.querySelector('b').textContent = fileName;
  pickEl.onclick = e => {
    const a = e.target.dataset.a;
    if (!a) return;
    pickEl.hidden = true;
    if (a === 'use') applyModified(pickEl.querySelector('select').value, geo, fileName);
  };
}

function bboxOf(geo) { geo.computeBoundingBox(); return geo.boundingBox.clone(); }

function applyModified(base, geo, fileName) {
  const info = stlParts[base];
  const orig = info.meshes[0].userData.origGeo || info.meshes[0].geometry;
  for (const m of info.meshes) {
    m.userData.origGeo ||= m.geometry;
    m.geometry = geo;
    m.userData.modified = fileName;
    collider.invalidate(m);
    collider.refreshGeometry(m);
  }
  const ob = bboxOf(orig), nb = bboxOf(geo);
  info.mod = {
    file: fileName, geo,
    vol: volumeCm3(geo),
    shift: nb.getCenter(new THREE.Vector3()).sub(ob.getCenter(new THREE.Vector3())),
    oldSize: ob.getSize(new THREE.Vector3()), newSize: nb.getSize(new THREE.Vector3()),
  };
  collVersion++;
  applyTheme();
  renderMods();
  notify(`Testing ${fileName} as ${pretty(base)}${info.meshes.length > 1 ? ` (all ${info.meshes.length})` : ''}.`);
}

function revertModified(base) {
  const info = stlParts[base];
  for (const m of info.meshes) {
    if (!m.userData.origGeo) continue;
    m.geometry = m.userData.origGeo;
    delete m.userData.origGeo;
    m.userData.modified = false;
    collider.invalidate(m);
  }
  info.mod = null;
  collVersion++;
  applyTheme();
  renderMods();
}

// Move the new geometry so its bounding-box centre matches the original's.
function centreOnOriginal(base) {
  const info = stlParts[base];
  const { geo, shift } = info.mod;
  geo.translate(-shift.x, -shift.y, -shift.z);
  geo.boundsTree = null;
  for (const m of info.meshes) { collider.invalidate(m); collider.refreshGeometry(m); }
  shift.set(0, 0, 0);
  collVersion++;
  renderMods();
}

const mm = v => `${v.x.toFixed(0)}×${v.y.toFixed(0)}×${v.z.toFixed(0)}`;
function renderMods() {
  const items = Object.entries(stlParts).filter(([, i]) => i.mod);
  document.getElementById('modsEmpty').hidden = items.length > 0;
  document.getElementById('rangeBox').hidden = !items.length;
  rangeOut.innerHTML = '';
  modsEl.innerHTML = items.map(([base, i]) => {
    const dv = i.mod.vol - i.volume;
    const dg = dv * PETG_G_PER_CM3 * PRINT_FILL;
    const moved = i.mod.shift.length();
    const sizeChanged = Math.max(...['x', 'y', 'z'].map(k => Math.abs(i.mod.newSize[k] - i.mod.oldSize[k]))) > 0.5;
    return `<li data-base="${base}">
      <div class="row"><span><b>${pretty(base)}</b>${i.meshes.length > 1 ? ` ×${i.meshes.length}` : ''}</span>
        <button data-a="revert">Revert</button></div>
      <div class="dim">${escapeHtml(i.mod.file)}</div>
      <div class="dim">Volume ${i.volume.toFixed(1)} → ${i.mod.vol.toFixed(1)} cm³
        (${dv >= 0 ? '+' : ''}${dv.toFixed(1)} cm³, about ${dg >= 0 ? '+' : ''}${dg.toFixed(0)} g each printed)</div>
      ${sizeChanged ? `<div class="dim">Size ${mm(i.mod.oldSize)} → ${mm(i.mod.newSize)} mm</div>` : ''}
      ${moved > 3 ? `<div class="note">Its centre sits ${moved.toFixed(0)} mm away from the original's. If it looks out of place,
        the export used a different origin. <button data-a="centre">Centre on original</button></div>` : ''}
    </li>`;
  }).join('');
}
const escapeHtml = s => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
modsEl?.addEventListener('click', e => {
  const a = e.target.dataset.a, base = e.target.closest('li')?.dataset.base;
  if (a === 'revert') revertModified(base);
  if (a === 'centre') centreOnOriginal(base);
});

let dragDepth = 0;
addEventListener('dragover', e => e.preventDefault());   // never let the browser open a dropped file
if (PAGE === 'test') {
  document.getElementById('file').addEventListener('change', e => { handleFiles(e.target.files); e.target.value = ''; });
  addEventListener('dragenter', e => { if (e.dataTransfer?.types.includes('Files')) { dragDepth++; dropEl.hidden = false; } });
  addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; dropEl.hidden = true; } });
  addEventListener('drop', e => {
    e.preventDefault(); dragDepth = 0; dropEl.hidden = true;
    if (!collider) { notify('Still loading. Drop it again in a moment.'); return; }
    handleFiles(e.dataTransfer.files);
  });
} else {
  addEventListener('drop', e => { e.preventDefault(); notify('To try a modified STL, open the "Test a part" page.'); });
}

// Test page: sweep every joint from home with the modified parts in place and
// compare each joint's range with the original CAD's.
const rangeBtn = document.getElementById('rangeCheck');
const rangeOut = document.getElementById('rangeOut');
rangeBtn?.addEventListener('click', async () => {
  if (!collider) return;
  rangeBtn.disabled = true;
  rangeOut.innerHTML = '<p class="dim">Checking each joint… this takes a few seconds.</p>';
  const home = Object.fromEntries(JOINTS.map(j => [j.id, j.home]));
  const atHome = collidesAt(home);
  if (atHome) {
    rangeOut.innerHTML = `<p class="note-bad">Your part already collides in the home pose
      (${atHome.map(h => `${pretty(h.a.userData.name)} hits ${pretty(h.b.userData.name)}`).slice(0, 3).join('; ')}).
      Fix that first; the ranges can't be measured from a colliding pose.</p>`;
    rangeBtn.disabled = false;
    return;
  }
  for (const j of JOINTS) await measureJoint(j, home);
  const rng = (lo, hi, j) => `${fmtJ(j, lo)} to ${fmtJ(j, hi)}`;
  const rows = JOINTS.map(j => {
    const [olo, ohi] = DEFAULT_LIMITS[j.id];
    const d = (j.hi - j.lo) - (ohi - olo);
    const cls = d < -0.5 ? 'worse' : d > 0.5 ? 'better' : '';
    const txt = Math.abs(d) < 0.5 ? 'same' : `${d > 0 ? '+' : ''}${d.toFixed(0)}°`;
    return `<tr class="${cls}"><td>${j.name}</td><td>${rng(olo, ohi, j)}</td><td>${rng(j.lo, j.hi, j)}</td><td>${txt}</td></tr>`;
  }).join('');
  rangeOut.innerHTML = `<table class="ranges"><thead><tr><th>Joint</th><th>Original</th><th>With your parts</th><th>Change</th></tr></thead>
    <tbody>${rows}</tbody></table>
    <p class="dim small">Ranges are where parts first touch, ${LIMIT_MARGIN}° inside, starting from home. The joints on the
      right now use these limits on this page only.</p>`;
  rangeBtn.disabled = false;
});

// ---------------------------------------------------------------- loop ----
const vp = document.getElementById('viewport');
let last = performance.now();
function frame(now) {
  const dt = Math.min(0.25, (now - last) / 1000); last = now;   // keep true speed at low frame rates
  step(dt);
  applyPose();
  maybeCheckCollisions(now);
  updateTip();
  const r = vp.getBoundingClientRect();
  const pr = renderer.getPixelRatio();
  if (cv.width !== Math.round(r.width * pr) || cv.height !== Math.round(r.height * pr)) {
    renderer.setSize(r.width, r.height, false);
    camera.aspect = r.width / r.height; camera.updateProjectionMatrix();
  }
  controls.update();
  renderer.render(scene, camera);
  renderJointRows();
  renderReadout();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
load().then(highlight).catch(err => {
  console.error(err);
  loadMsg.textContent = 'Could not load the model. Serve the project folder over http (see README).';
});

// expose for debugging in the console
window.hud = { JOINTS, meshes, G, fingerRig, padLocal, camera, raycaster, get hits() { return hits; },
  get homeOverlaps() { return homeOverlaps; }, get collMs() { return collMs; },
  // Collisions for an arbitrary pose, without moving the displayed arm.
  checkPose(pose) {
    const saved = JOINTS.map(j => j.cur);
    for (const j of JOINTS) j.cur = pose[j.id] ?? 0;
    applyPose();
    const h = runCheck({ skipPair: (a, b) => baseline.has(pairKey(a, b)) && !isMod(a) && !isMod(b) });
    JOINTS.forEach((j, i) => { j.cur = saved[i]; });
    applyPose();
    return h;
  } };
