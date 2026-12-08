// Dimensions page: overall arm measurements, a sortable table of every part's
// size and volume, and a 3D preview with a size box and point-to-point measuring.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import { acceleratedRaycast, MeshBVH } from 'three-mesh-bvh';
import { volumeCm3 } from './collision.js';
import { PIV, BENCH_Z, TIP_X, JOINTS, DEFAULT_LIMITS, SECTIONS, sectionOf, pretty } from './arm-data.js';

const $ = id => document.getElementById(id);
const SEC_NAME = Object.fromEntries(SECTIONS);
const SEC_ORDER = Object.fromEntries(SECTIONS.map(([k], i) => [k, i]));
const f0 = v => v.toFixed(0), f1 = v => v.toFixed(1);
const escapeHtml = s => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

// ------------------------------------------------------------ arm summary --
const dist2 = (a, b) => Math.hypot(b[0] - a[0], b[2] - a[2]);
const upper = dist2(PIV.shoulder, PIV.elbow);
const fore = dist2(PIV.elbow, PIV.wrist);
const hand = TIP_X - PIV.wrist[0];
function renderGlance(printed) {
  const stats = [
    ['Upper arm', `${f0(upper)} mm`, 'shoulder pivot to elbow pivot'],
    ['Forearm', `${f0(fore)} mm`, 'elbow pivot to wrist pivot'],
    ['Wrist to fingertips', `${f0(hand)} mm`, 'wrist pivot to fingertips'],
    ['Shoulder height', `${f0(PIV.shoulder[2] - BENCH_Z)} mm`, 'shoulder pivot above the bench'],
    ['Longest reach', `${f0(upper + fore + hand)} mm`, 'shoulder to fingertips, arm straight'],
    ['Printed parts', printed ? `${printed.pieces} pieces` : '…', printed ? `${printed.files} STL files, ${f0(printed.vol)} cm³ solid` : ''],
  ];
  $('glance').innerHTML = stats.map(([k, v, d]) => `<div class="stat"><span class="k">${k}</span><b>${v}</b><span class="d">${d}</span></div>`).join('');
}
renderGlance(null);
$('jtable').innerHTML = `<thead><tr><th>Joint</th><th>Servo travel</th><th>Allowed range</th></tr></thead><tbody>${
  JOINTS.map(j => {
    const [lo, hi] = DEFAULT_LIMITS[j.id];
    const r = j.grip ? `${lo}° to ${hi}° (open to closed)` : `${lo >= 0 ? '+' : ''}${lo}° to +${hi}° from home`;
    return `<tr><td>${j.name}</td><td>${j.range}°</td><td>${r}</td></tr>`;
  }).join('')}</tbody>`;

// ---------------------------------------------------------------- loading --
const modelBase = new URL('model/', location.href);
const stlLoader = new STLLoader();
async function loadBin(url) {
  const buf = await (await fetch(url)).arrayBuffer();
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf), 3));
  return g;
}
// One row per STL file (printed) or per bought part type (left/right copies merged).
const boughtKey = n => n.replace(/(J\d)[LR]$/, '$1').replace(/_([LR]|\d+)$/, '');
let rows = [];

async function load() {
  const asm = await (await fetch(new URL('assembly.json', modelBase))).json();
  const byKey = new Map();
  for (const p of asm.parts) {
    const file = p.stl ? p.stl.split('/').pop() : null;
    const key = file || boughtKey(p.name);
    let r = byKey.get(key);
    if (!r) {
      r = {
        key, file, type: file ? 'printed' : 'bought', qty: 0, sec: sectionOf(p.name),
        name: file ? file.replace(/_x\d+\.stl$/i, '').replace(/\.stl$/i, '') : key,
        url: new URL(p.stl || p.mesh, modelBase).href, color: p.color, metal: p.metal, vol: p.volume_cm3,
      };
      byKey.set(key, r);
    }
    r.qty++;
  }
  rows = [...byKey.values()];
  let done = 0;
  await Promise.all(rows.map(async r => {
    r.geo = r.file ? await stlLoader.loadAsync(r.url) : await loadBin(r.url);
    r.geo.computeBoundingBox();
    const s = r.geo.boundingBox.getSize(new THREE.Vector3());
    [r.x, r.y, r.z] = [s.x, s.y, s.z];
    r.vol ??= volumeCm3(r.geo);
    $('loadmsg').textContent = `Loading parts… ${++done}/${rows.length}`;
  }));
  $('loadmsg').hidden = true;
  const pr = rows.filter(r => r.type === 'printed');
  renderGlance({ files: pr.length, pieces: pr.reduce((a, r) => a + r.qty, 0), vol: pr.reduce((a, r) => a + r.vol * r.qty, 0) });
  $('fSec').innerHTML += SECTIONS.map(([k, l]) => `<option value="${k}">${l}</option>`).join('');
  renderTable();
  const fromHash = decodeURIComponent(location.hash.slice(1));
  select(rows.find(r => r.name === fromHash) || rows.find(r => r.name === 'palm') || rows[0]);
}

// ------------------------------------------------------------------ table --
let sortK = 'sec', sortDir = 1, current = null;
const tbody = $('ptable').querySelector('tbody');
function renderTable() {
  const q = $('q').value.trim().toLowerCase().replace(/\s+/g, '_');
  const ft = $('fType').value, fs = $('fSec').value;
  const shown = rows.filter(r => (!q || r.name.includes(q) || (r.file || '').toLowerCase().includes(q))
    && (!ft || r.type === ft) && (!fs || r.sec === fs));
  const val = r => (sortK === 'sec' ? SEC_ORDER[r.sec] * 1000 + (r.type === 'bought') * 100 : r[sortK]);
  shown.sort((a, b) => {
    const va = val(a), vb = val(b);
    const c = typeof va === 'string' ? va.localeCompare(vb) : va - vb;
    return (c || a.name.localeCompare(b.name)) * sortDir;
  });
  tbody.innerHTML = shown.map(r => `<tr data-key="${escapeHtml(r.key)}" class="${r === current ? 'sel' : ''}">
    <td>${pretty(r.name)}</td><td>${SEC_NAME[r.sec]}</td><td class="dim">${r.type}</td>
    <td class="num">${r.qty}</td><td class="num">${f1(r.x)}</td><td class="num">${f1(r.y)}</td><td class="num">${f1(r.z)}</td>
    <td class="num">${f1(r.vol)}</td>
    <td>${r.file ? `<a href="${r.url}" download title="Download ${escapeHtml(r.file)}">STL</a>` : ''}</td></tr>`).join('');
  $('partCount').textContent = shown.length === rows.length ? `${rows.length} kinds` : `${shown.length} of ${rows.length}`;
  for (const th of $('ptable').querySelectorAll('th[data-k]')) {
    th.classList.toggle('sorted', th.dataset.k === sortK);
    th.dataset.dir = th.dataset.k === sortK ? (sortDir > 0 ? '▲' : '▼') : '';
  }
}
$('ptable').querySelector('thead').addEventListener('click', e => {
  const k = e.target.closest('th')?.dataset.k;
  if (!k) return;
  sortDir = k === sortK ? -sortDir : (['name', 'sec', 'type'].includes(k) ? 1 : -1);
  sortK = k;
  renderTable();
});
tbody.addEventListener('click', e => {
  if (e.target.closest('a')) return;
  const tr = e.target.closest('tr');
  if (tr) select(rows.find(r => r.key === tr.dataset.key));
});
for (const id of ['q', 'fType', 'fSec']) $(id).addEventListener('input', renderTable);

// ---------------------------------------------------------------- preview --
const cv = $('pv'), view = $('pvview'), labelsEl = $('labels');
const renderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 1, 20000);
camera.up.set(0, 0, 1);                       // parts are Z up, like on the print bed
const controls = new OrbitControls(camera, cv);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x30343a, 1.1));
const keyLight = new THREE.DirectionalLight(0xffffff, 1.5); keyLight.position.set(300, -500, 700); scene.add(keyLight);
const fill = new THREE.DirectionalLight(0xffffff, 0.4); fill.position.set(-500, 400, 200); scene.add(fill);
const holder = new THREE.Group(); scene.add(holder);
THREE.Mesh.prototype.raycast = acceleratedRaycast;

const PRINT_COLORS = { '#00ae42': '#2b5f43', '#0a8a3a': '#e4e6e1' };
let mesh = null, boxLines = null, grid = null, size = new THREE.Vector3();
const dimLabels = [];   // {el, at: Vector3}

function clearMeasure() {
  measurePts.length = 0;
  for (const o of measureObjs) holder.remove(o);
  measureObjs.length = 0;
  measureLabel.hidden = true;
  $('measure').textContent = 'Click two points on the part to measure between them.';
}

function select(r) {
  if (!r) return;
  current = r;
  history.replaceState(null, '', `#${encodeURIComponent(r.name)}`);
  for (const tr of tbody.querySelectorAll('tr')) tr.classList.toggle('sel', tr.dataset.key === r.key);
  $('pvName').textContent = pretty(r.name);
  $('pvFile').textContent = r.file ? `${r.file} · ×${r.qty}` : `bought · ×${r.qty}`;
  clearMeasure();
  holder.clear();
  const geo = r.geo.clone();
  geo.computeBoundingBox();
  // centre on the origin with the bottom on z = 0 (the print bed)
  const bb = geo.boundingBox, c = bb.getCenter(new THREE.Vector3());
  geo.translate(-c.x, -c.y, -bb.min.z);
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  geo.boundsTree = new MeshBVH(geo);
  mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
    color: PRINT_COLORS[r.color] || r.color, roughness: r.metal ? 0.3 : 0.55, metalness: r.metal ? 0.7 : 0.05,
    side: THREE.DoubleSide,
  }));
  holder.add(mesh);
  geo.boundingBox.getSize(size);
  const b = geo.boundingBox;
  boxLines = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(size.x, size.y, size.z)),
    new THREE.LineBasicMaterial({ color: 0x6cc08f, transparent: true, opacity: 0.8 }));
  boxLines.position.set(0, 0, size.z / 2);
  boxLines.visible = $('showBox').checked;
  holder.add(boxLines);
  const g = Math.max(size.x, size.y) * 1.6;
  grid = new THREE.GridHelper(g, 10, 0x3a3f45, 0x262a2e);
  grid.rotation.x = Math.PI / 2;
  holder.add(grid);
  // size labels on three edges of the box
  labelsEl.querySelectorAll('.dimlabel').forEach(el => el.remove());
  dimLabels.length = 0;
  for (const [txt, at] of [
    [`X ${f1(size.x)}`, new THREE.Vector3(0, b.min.y, 0)],
    [`Y ${f1(size.y)}`, new THREE.Vector3(b.max.x, 0, 0)],
    [`Z ${f1(size.z)}`, new THREE.Vector3(b.max.x, b.min.y, size.z / 2)],
  ]) {
    const el = document.createElement('div');
    el.className = 'dimlabel'; el.textContent = `${txt} mm`;
    labelsEl.append(el);
    dimLabels.push({ el, at });
  }
  // frame it from the front-right, a little above
  // fit the part's bounding sphere in whichever of the two view angles is narrower
  const rad = size.length() / 2;
  const aspect = view.clientWidth / Math.max(1, view.clientHeight);
  const vfov = THREE.MathUtils.degToRad(camera.fov);
  const hfov = 2 * Math.atan(Math.tan(vfov / 2) * aspect);
  const dist = rad / Math.sin(Math.min(vfov, hfov) / 2) * 1.05;
  controls.target.set(0, 0, size.z / 2);
  camera.position.copy(controls.target).add(new THREE.Vector3(0.55, -1, 0.6).normalize().multiplyScalar(dist));
  camera.near = dist / 100; camera.far = dist * 20; camera.updateProjectionMatrix();
}
$('showBox').addEventListener('change', e => {
  if (boxLines) boxLines.visible = e.target.checked;
  for (const d of dimLabels) d.el.hidden = !e.target.checked;
});

// ------------------------------------------------- point-to-point measure --
const measurePts = [], measureObjs = [];
const measureLabel = document.createElement('div');
measureLabel.className = 'dimlabel measure-label'; measureLabel.hidden = true;
labelsEl.append(measureLabel);
const raycaster = new THREE.Raycaster();
raycaster.firstHitOnly = true;
let downAt = null;
cv.addEventListener('pointerdown', e => { downAt = [e.clientX, e.clientY]; });
cv.addEventListener('pointerup', e => {
  if (!mesh || !downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4 || e.button !== 0) return;
  const r = cv.getBoundingClientRect();
  raycaster.setFromCamera({ x: (e.clientX - r.left) / r.width * 2 - 1, y: -(e.clientY - r.top) / r.height * 2 + 1 }, camera);
  const hit = raycaster.intersectObject(mesh, false)[0];
  if (!hit) return;
  if (measurePts.length === 2) clearMeasure();
  measurePts.push(hit.point.clone());
  const dot = new THREE.Mesh(new THREE.SphereGeometry(size.length() / 160, 12, 8),
    new THREE.MeshBasicMaterial({ color: 0xe3b04b, depthTest: false }));
  dot.renderOrder = 2;
  dot.position.copy(hit.point);
  holder.add(dot); measureObjs.push(dot);
  if (measurePts.length === 1) { $('measure').textContent = 'Now click a second point.'; return; }
  const [a, b] = measurePts;
  const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]),
    new THREE.LineBasicMaterial({ color: 0xe3b04b, depthTest: false }));
  line.renderOrder = 2;
  holder.add(line); measureObjs.push(line);
  const d = b.clone().sub(a);
  measureLabel.textContent = `${f1(d.length())} mm`;
  measureLabel.hidden = false;
  $('measure').innerHTML = `<b>${f1(d.length())} mm</b> <span class="dim">(X ${f1(Math.abs(d.x))} · Y ${f1(Math.abs(d.y))} · Z ${f1(Math.abs(d.z))})</span>`;
});
$('clearMeasure').addEventListener('click', clearMeasure);

// -------------------------------------------------------------------- loop --
const _p = new THREE.Vector3();
function place(el, at) {
  _p.copy(at).project(camera);
  el.style.transform = `translate(-50%, -50%) translate(${(_p.x + 1) / 2 * view.clientWidth}px, ${(1 - _p.y) / 2 * view.clientHeight}px)`;
  el.style.visibility = _p.z < 1 ? '' : 'hidden';
}
function frame() {
  const w = view.clientWidth, h = view.clientHeight, pr = renderer.getPixelRatio();
  if (cv.width !== Math.round(w * pr) || cv.height !== Math.round(h * pr)) {
    renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.updateProjectionMatrix();
  }
  controls.update();
  renderer.render(scene, camera);
  for (const d of dimLabels) place(d.el, d.at);
  if (measurePts.length === 2) place(measureLabel, measurePts[0].clone().add(measurePts[1]).multiplyScalar(0.5));
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
load().catch(err => {
  console.error(err);
  $('loadmsg').textContent = 'Could not load the parts.';
});
