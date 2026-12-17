// Inverse kinematics, same as arm/ik.py: grab point (x, y, z) -> joint angles.
import { PIV, TIP_X, BENCH_Z } from './arm-data.js';

const D = Math.PI / 180;
const S = [PIV.shoulder[0], PIV.shoulder[2]];
const E = [PIV.elbow[0], PIV.elbow[2]];
const W = [PIV.wrist[0], PIV.wrist[2]];
export const GRASP_X = TIP_X - 25;                 // between the finger pads, as the readout
const L1 = Math.hypot(E[0] - S[0], E[1] - S[1]);
const L2 = Math.hypot(W[0] - E[0], W[1] - E[1]);
const L3 = GRASP_X - W[0];
const A1 = Math.atan2(E[1] - S[1], E[0] - S[0]) / D;
const A2 = Math.atan2(W[1] - E[1], W[0] - E[0]) / D;

const RISER = [-134, 80, 106, 6];                  // x from, x to, half width, top z
const PILLAR = [[-111, 84], [-85, 519]];            // camera post, camera head: front x, bottom z
const CLEARANCE = 10;
const RADIUS = { upper: 30, fore: 40 };
const HAND_LOW = [[-20, -40], [80, -40], [100, -56], [120, -73], [150, -86], [200, -83]];
const PITCHES = [...Array(19).keys()].map(i => -5 * i).concat([5, 10, 15, 20, 25, 30, 35, 40, 45]);

function chain(a) {
  const a1 = (A1 + a.shoulder) * D, a2 = (A2 + a.shoulder + a.elbow) * D;
  const p = a2 - A2 * D + a.wrist * D;
  const e = [S[0] + L1 * Math.cos(a1), S[1] + L1 * Math.sin(a1)];
  const w = [e[0] + L2 * Math.cos(a2), e[1] + L2 * Math.sin(a2)];
  return { e, w, p };
}

export function forward(a) {
  const { w, p } = chain(a);
  const r = w[0] + L3 * Math.cos(p), h = w[1] + L3 * Math.sin(p);
  return [r * Math.cos(a.base * D), r * Math.sin(a.base * D), h];
}

function solvePitch(x, y, z, pitch) {
  const r = Math.hypot(x, y) - S[0], h = z - S[1], p = pitch * D;
  const rw = r - L3 * Math.cos(p), hw = h - L3 * Math.sin(p);
  const d = Math.hypot(rw, hw);
  if (d > L1 + L2 || d < Math.abs(L1 - L2)) return null;
  const g = Math.acos((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d));
  const eps = Math.acos((L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2));
  const a1 = (Math.atan2(hw, rw) + g) / D;
  const a2 = a1 - (180 - eps / D);
  return { base: Math.atan2(y, x) / D, shoulder: a1 - A1, elbow: (a2 - a1) - (A2 - A1), wrist: pitch - a2 + A2 };
}

function hitsSomething(a) {
  const { e, w, p } = chain(a);
  const low = [];
  for (const [p0, p1, rad] of [[S, e, RADIUS.upper], [e, w, RADIUS.fore]])
    for (let i = 0; i <= 8; i++) low.push([p0[0] + (p1[0] - p0[0]) * i / 8, p0[1] + (p1[1] - p0[1]) * i / 8 - rad]);
  for (const [u, v] of HAND_LOW) low.push([w[0] + u * Math.cos(p) - v * Math.sin(p), w[1] + u * Math.sin(p) + v * Math.cos(p)]);
  const pad = RADIUS.fore, c = Math.cos(a.base * D), s = Math.sin(a.base * D);
  for (const [r, z] of low) {
    const x = r * c, y = r * s;
    const onRiser = x >= RISER[0] - pad && x <= RISER[1] + pad && Math.abs(y) <= RISER[2] + pad;
    if (z < (onRiser ? RISER[3] : BENCH_Z) + CLEARANCE) return true;
  }
  const centre = [];
  for (let i = 0; i <= 8; i++) centre.push([e[0] + (w[0] - e[0]) * i / 8, e[1] + (w[1] - e[1]) * i / 8]);
  for (let u = 0; u <= 200; u += 25) centre.push([w[0] + u * Math.cos(p), w[1] + u * Math.sin(p)]);
  return centre.some(([r, z]) => PILLAR.some(([front, bottom]) => r < front + 20 && z > bottom - 20));
}

// limits: {joint id: [lo, hi]}. Returns {angles, pitch} or {error}.
export function solve(x, y, z, limits, pitch = null) {
  let reason = 'too far';
  for (const p of pitch === null ? PITCHES : [pitch]) {
    const a = solvePitch(x, y, z, p);
    if (!a) continue;
    const bad = Object.keys(a).filter(j => a[j] < limits[j][0] || a[j] > limits[j][1]);
    if (bad.length) { reason = `${bad.join(', ')} out of limits`; continue; }
    if (hitsSomething(a)) { reason = 'arm would hit the riser, bench or camera'; continue; }
    return { angles: a, pitch: p };
  }
  return { error: reason };
}
