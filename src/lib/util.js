import * as THREE from 'three';
import * as BGU from 'three/addons/utils/BufferGeometryUtils.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), mix = (a, b, t) => a + (b - a) * t, ss = (a, b, x) => { x = clamp((x - a) / (b - a)); return x * x * (3 - 2 * x); };
export const ease = { inOut: (t) => t < .5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2, out: (t) => 1 - (1 - t) ** 3, in: (t) => t * t * t, back: (t) => { const c = 1.7; return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2; }, elastic: (t) => t <= 0 ? 0 : t >= 1 ? 1 : 2 ** (-9 * t) * Math.sin((t * 9 - .75) * 2.0944) + 1 };
export function rng(seed) { let s = (seed * 2654435761) >>> 0 || 1; const r = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; r.range = (a, b) => a + (b - a) * r(); r.pick = (a) => a[Math.floor(r() * a.length)]; r.int = (a, b) => Math.floor(r.range(a, b + 1)); r.chance = (p) => r() < p; return r; }
// geometry in world-ish space: everything returns BufferGeometry, transform with at(), join with merge()
const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), E = new THREE.Euler(), S = new THREE.Vector3(), P = new THREE.Vector3();
export const mtx = (x = 0, y = 0, z = 0, rx = 0, ry = 0, rz = 0, s = 1) => new THREE.Matrix4().compose(P.set(x, y, z), Q.setFromEuler(E.set(rx, ry, rz)), Array.isArray(s) ? S.fromArray(s) : S.set(s, s, s));
export const at = (g, x, y, z, rx, ry, rz, s) => g.clone().applyMatrix4(mtx(x, y, z, rx, ry, rz, s));
export const box = (w, h, d, r = .04, seg = 2) => r > 0 ? new RoundedBoxGeometry(w, h, d, seg, Math.min(r, w / 2.01, h / 2.01, d / 2.01)) : new THREE.BoxGeometry(w, h, d);
export const cyl = (r1, r2, h, n = 24, open = false) => new THREE.CylinderGeometry(r1, r2, h, n, 1, open), ball = (r, n = 24) => new THREE.SphereGeometry(r, n, n * .6 | 0), torus = (R, r, n = 32, k = 10, arc = 6.2832) => new THREE.TorusGeometry(R, r, k, n, arc);
export const lathe = (pts, n = 40) => new THREE.LatheGeometry(pts.map(p => new THREE.Vector2(p[0], p[1])), n);
export const tube = (pts, r = .05, n = 40, k = 8, closed = false) => new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts.map(p => new THREE.Vector3(...p)), closed), n, r, k, closed);
export const extrude = (shape, depth, bevel = .03) => new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: bevel > 0, bevelSize: bevel, bevelThickness: bevel, bevelSegments: 2, curveSegments: 16 });
export function merge(list) { const a = list.filter(Boolean).map(g => { g = g.index ? g.toNonIndexed() : g.clone(); for (const k of Object.keys(g.attributes)) if (!['position', 'normal', 'uv'].includes(k)) g.deleteAttribute(k); if (!g.attributes.uv) g.setAttribute('uv', new THREE.Float32BufferAttribute(new Float32Array(g.attributes.position.count * 2), 2)); g.morphAttributes = {}; return g; }); const m = BGU.mergeGeometries(a); return BGU.mergeVertices(m, 1e-4); }
export function mesh(geo, mat, cast = true, recv = true) { const m = new THREE.Mesh(geo, mat); m.castShadow = cast; m.receiveShadow = recv; return m; }
// list of Matrix4 (or {m, c:color}) -> one InstancedMesh
export function inst(geo, mat, list, cast = true) { const m = new THREE.InstancedMesh(geo, mat, list.length), c = new THREE.Color(); list.forEach((q, i) => { m.setMatrixAt(i, q.m || q); if (q.c !== undefined) m.setColorAt(i, c.set(q.c)); }); m.castShadow = cast; m.receiveShadow = true; m.frustumCulled = false; return m; }
