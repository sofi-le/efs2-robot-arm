// Part-on-part collision checks on the real triangle meshes (three-mesh-bvh).
//
// Parts are grouped into rigid groups (everything that moves together). Only
// parts in different groups can collide. Contact right at a joint (journal in
// its bearing, servo horn on its shaft, finger on its pin) is expected, so
// each joint has a "zone" around its axis where touching is ignored, but only
// for the joints that actually lie between the two parts.
import * as THREE from 'three';
import { MeshBVH } from 'three-mesh-bvh';

// Kinematic tree: group -> parent group. A group's joint connects it to its parent.
export const PARENT = {
  fixed: null, base: 'fixed', shoulder: 'base', elbow: 'shoulder', wrist: 'elbow',
  roll: 'wrist', finger_1: 'roll', finger_2: 'roll', finger_3: 'roll', spool: 'roll',
};

function chain(g) { const out = []; for (; g; g = PARENT[g]) out.push(g); return out; }

// Joints between two groups: walk both up to the common ancestor.
export function jointsBetween(a, b) {
  const ca = chain(a), cb = chain(b);
  const common = ca.find(g => cb.includes(g));
  return [...ca.slice(0, ca.indexOf(common)), ...cb.slice(0, cb.indexOf(common))];
}

export class Collider {
  /**
   * @param root    THREE.Object3D whose local frame is the assembly frame (mm, z up)
   * @param zones   group -> (pointAssembly) => true if the point is inside that joint's zone
   */
  constructor(root, zones) {
    this.root = root;
    this.zones = zones;
    this.parts = [];                 // {mesh, group}
    this._m = new THREE.Matrix4();
    this._inv = new THREE.Matrix4();
    this._line = new THREE.Line3();
    this._p = new THREE.Vector3();
    this._boxes = new Map();
    // pair -> {sig, local} : result cached until the pair's relative pose changes
    this._cache = new Map();
  }

  invalidate(mesh) {
    for (const k of this._cache.keys()) if (k.includes(mesh.uuid)) this._cache.delete(k);
  }

  add(mesh, group) {
    const g = mesh.geometry;
    if (!g.boundsTree) g.boundsTree = new MeshBVH(g);
    if (!g.boundingBox) g.computeBoundingBox();
    this.parts.push({ mesh, group });
  }

  refreshGeometry(mesh) {
    const g = mesh.geometry;
    if (!g.boundsTree) g.boundsTree = new MeshBVH(g);
    g.computeBoundingBox();
  }

  /** Returns [{a, b, ga, gb, point (assembly coords)}], at most one contact per pair. */
  check({ skipPair } = {}) {
    const rootInv = this._inv.copy(this.root.matrixWorld).invert();
    const boxes = this.parts.map(p => {
      let b = this._boxes.get(p.mesh);
      if (!b) { b = new THREE.Box3(); this._boxes.set(p.mesh, b); }
      return b.copy(p.mesh.geometry.boundingBox).applyMatrix4(p.mesh.matrixWorld);
    });
    const hits = [];
    for (let i = 0; i < this.parts.length; i++) {
      const A = this.parts[i];
      for (let j = i + 1; j < this.parts.length; j++) {
        const B = this.parts[j];
        if (A.group === B.group) continue;
        if (!boxes[i].intersectsBox(boxes[j])) continue;
        if (skipPair && skipPair(A.mesh, B.mesh)) continue;
        const joints = jointsBetween(A.group, B.group);
        const toA = this._m.copy(A.mesh.matrixWorld).invert().multiply(B.mesh.matrixWorld);
        const key = A.mesh.uuid + B.mesh.uuid;
        const sig = toA.elements.map(v => v.toFixed(3)).join();
        let entry = this._cache.get(key);
        if (!entry || entry.sig !== sig) {
          let local = null;   // contact in A's local frame
          // A triangle lying wholly inside a joint zone can only make joint-zone
          // contact (zones are convex), so skip it before the costly triangle test.
          const zoneFns = joints.map(g => this.zones[g]).filter(Boolean);
          const toAsm = new THREE.Matrix4().multiplyMatrices(rootInv, A.mesh.matrixWorld);
          const v = new THREE.Vector3();
          const inside = t => {
            for (const p of [t.a, t.b, t.c]) {
              v.copy(p).applyMatrix4(toAsm);
              if (!zoneFns.some(f => f(v))) return false;
            }
            return true;
          };
          const triCount = g => (g.index ? g.index.count : g.attributes.position.count) / 3;
          const memo1 = zoneFns.length ? new Int8Array(triCount(A.mesh.geometry)) : null;
          const memo2 = zoneFns.length ? new Int8Array(triCount(B.mesh.geometry)) : null;
          A.mesh.geometry.boundsTree.bvhcast(B.mesh.geometry.boundsTree, toA, {
            intersectsTriangles: (t1, t2, i1, i2) => {
              if (memo1) {
                if (!memo1[i1]) memo1[i1] = inside(t1) ? 1 : 2;
                if (memo1[i1] === 1) return false;
                if (!memo2[i2]) memo2[i2] = inside(t2) ? 1 : 2;   // t2 is already in A's frame
                if (memo2[i2] === 1) return false;
              }
              this._line.start.set(0, 0, 0); this._line.end.set(0, 0, 0);
              if (!t1.intersectsTriangle(t2, this._line)) return false;
              // segment centre, or the triangle's centre when no segment is reported
              if (this._line.distanceSq() > 0) this._line.getCenter(this._p);
              else t1.getMidpoint(this._p);
              const local_ = this._p.clone();
              this._p.applyMatrix4(A.mesh.matrixWorld).applyMatrix4(rootInv);
              if (joints.some(g => this.zones[g] && this.zones[g](this._p))) return false;
              local = local_;
              return true;
            },
          });
          entry = { sig, local };
          this._cache.set(key, entry);
        }
        if (entry.local) {
          const point = entry.local.clone().applyMatrix4(A.mesh.matrixWorld).applyMatrix4(rootInv);
          hits.push({ a: A.mesh, b: B.mesh, ga: A.group, gb: B.group, point });
        }
      }
    }
    return hits;
  }
}

// Signed-volume of a triangle-soup geometry in cm^3 (mm input).
export function volumeCm3(geometry) {
  const pos = geometry.attributes.position;
  const idx = geometry.index;
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  let v = 0;
  const n = idx ? idx.count : pos.count;
  for (let i = 0; i < n; i += 3) {
    const i0 = idx ? idx.getX(i) : i, i1 = idx ? idx.getX(i + 1) : i + 1, i2 = idx ? idx.getX(i + 2) : i + 2;
    a.fromBufferAttribute(pos, i0); b.fromBufferAttribute(pos, i1); c.fromBufferAttribute(pos, i2);
    v += a.dot(b.cross(c)) / 6;
  }
  return Math.abs(v) / 1000;
}
