// The rest shape of the hero, in "body space": x to his left, y up from the bottom of the body (0..BH), z forward.
import * as THREE from 'three'; import { clamp } from '../lib/util.js';
export const BH = 1.08, HX = .675, HZ = .40, R = .275, HIP = .37;          // body height, half width, half depth, corner radius, height of the body bottom over the ground
const IX = HX - R, IY = BH / 2 - R, IZ = HZ - R, CY = BH / 2;
export const LEN = .030;                                                    // length of the wool
export const EYE = { x: .222, y: .625, rx: .080, ry: .138, rz: .060 };
export const LEGX = [-.470, -.158, .158, .470];
// soft pillow on every side, so that the big faces are never flat
const pillow = (v) => { const X = 1 - (v.x / HX) ** 2, Y = 1 - ((v.y - CY) / CY) ** 2, Z = 1 - (v.z / HZ) ** 2, x = Math.max(X, 0), y = Math.max(Y, 0), z = Math.max(Z, 0); const low = 1 + .045 * (1 - clamp(v.y / BH)) ; v.x *= (1 + .035 * y * (.4 + .6 * z)) * low; v.z *= (1 + .12 * x * y) * low; v.y = CY + (v.y - CY) * (1 + .035 * x * z); return v; };
// front surface z at (x, y)
const F = new THREE.Vector3();
export function frontZ(x, y) { let ox = x, oy = y; for (let i = 0; i < 5; i++) { rawFront(ox, oy); pillow(F); ox += (x - F.x) * .9; oy += (y - F.y) * .9; } return F.z; }
function rawFront(x, y) { const dx = Math.max(Math.abs(x) - IX, 0), dy = Math.max(Math.abs(y - CY) - IY, 0); F.set(x, y, IZ + Math.sqrt(Math.max(R * R - dx * dx - dy * dy, 0))); }
// horizontal outline at (original) height y, s = 0..1 around, starts at the front centre and runs towards +x. -> [x, y, z, nx, nz]
export function perim(s, y, grow = 0, out = []) { const dy = Math.max(Math.abs(y - CY) - IY, 0), r = Math.sqrt(Math.max(R * R - dy * dy, 0)), q = Math.PI / 2 * R, L = 4 * IX + 4 * IZ + 4 * q; let d = ((s % 1) + 1) % 1 * L, x, z, a;
  const seg = [IX, q, 2 * IZ, q, 2 * IX, q, 2 * IZ, q, IX]; let k = 0; while (k < 8 && d > seg[k]) { d -= seg[k]; k++; } const u = d / seg[k];
  if (k === 0) { x = d; z = IZ; a = Math.PI / 2; } else if (k === 1) { x = IX; z = IZ; a = Math.PI / 2 * (1 - u); } else if (k === 2) { x = IX; z = IZ - d; a = 0; } else if (k === 3) { x = IX; z = -IZ; a = -Math.PI / 2 * u; } else if (k === 4) { x = IX - d; z = -IZ; a = -Math.PI / 2; } else if (k === 5) { x = -IX; z = -IZ; a = -Math.PI / 2 * (1 + u); } else if (k === 6) { x = -IX; z = -IZ + d; a = Math.PI; } else if (k === 7) { x = -IX; z = IZ; a = Math.PI * (1 - u / 2); } else { x = -IX + d; z = IZ; a = Math.PI / 2; }
  const nx = Math.cos(a), nz = Math.sin(a); F.set(x + nx * r, y, z + nz * r); pillow(F); out[0] = F.x + nx * grow; out[1] = F.y; out[2] = F.z + nz * grow; out[3] = nx; out[4] = nz; return out; }
export function bodyGeo(sx, sy, sz) { const pos = [], idx = [], v = new THREE.Vector3(), c = new THREE.Vector3(), map = new Map(); const add = (x, y, z) => { const key = Math.round(x * 1e4) + '_' + Math.round(y * 1e4) + '_' + Math.round(z * 1e4); if (map.has(key)) return map.get(key); v.set(x, y, z); c.set(clamp(x, -IX, IX), clamp(y, -IY, IY), clamp(z, -IZ, IZ)); v.sub(c).normalize().multiplyScalar(R).add(c); v.y += CY; pillow(v); pos.push(v.x, v.y, v.z); map.set(key, pos.length / 3 - 1); return pos.length / 3 - 1; };
  // more rows where the box bends, so that the rounding stays smooth
  const line = (n, h, r) => { const a = []; for (let i = 0; i <= n; i++) { const u = i / n * 2 - 1, k = 1 - r / h, m = .42; const s = Math.sign(u), w = Math.abs(u); a.push(s * (w < m ? w / m * k * h : h - r * (1 - Math.tan((w - m) / (1 - m) * Math.PI / 4)))); } return a; };
  const X = line(sx, HX, R), Y = line(sy, CY, R), Z = line(sz, HZ, R); const face = (A, B, f, flip) => { for (let i = 0; i < A.length - 1; i++) for (let j = 0; j < B.length - 1; j++) { const a = add(...f(A[i], B[j])), b = add(...f(A[i + 1], B[j])), cc = add(...f(A[i + 1], B[j + 1])), d = add(...f(A[i], B[j + 1])); if (flip) idx.push(a, cc, b, a, d, cc); else idx.push(a, b, cc, a, cc, d); } };
  face(X, Y, (x, y) => [x, y, HZ], false); face(X, Y, (x, y) => [x, y, -HZ], true); face(Z, Y, (z, y) => [HX, y, z], true); face(Z, Y, (z, y) => [-HX, y, z], false); face(X, Z, (x, z) => [x, CY, z], true); face(X, Z, (x, z) => [x, -CY, z], false);
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(idx); g.computeVertexNormals(); return g; }
// a stub limb as a turned profile around +y; y = 0..1 along the control curve (length L), radius in units. Warped onto a curve in the shader
export function limbGeo(prof, L, k, sx = 1, sz = 1) { const P = [], N = [], I = []; const n = prof.length; for (let i = 0; i < n; i++) { const a = prof[Math.max(0, i - 1)], b = prof[Math.min(n - 1, i + 1)]; let ty = b[0] - a[0], tr = b[1] - a[1]; const l = Math.hypot(ty, tr) || 1; const nr = ty / l, ny = -tr / l; for (let j = 0; j < k; j++) { const an = j / k * 6.28318, c = Math.cos(an), s = Math.sin(an); P.push(c * prof[i][1] * sx, prof[i][0] / L, s * prof[i][1] * sz); const q = new THREE.Vector3(c * nr / sx, ny, s * nr / sz).normalize(); N.push(q.x, q.y, q.z); } }
  for (let i = 0; i < n - 1; i++) for (let j = 0; j < k; j++) { const a = i * k + j, b = i * k + (j + 1) % k, c = a + k, d = b + k; I.push(a, c, b, b, c, d); } return { P, N, I, L }; }
export const ARM = .62, LEG = .451, BROW = .150, HAND = .185, BOOT = .175; // lengths of the limbs in the suit; the last HAND / BOOT units never stretch
const cap = (y0, r, n, pw = 2, h = r) => Array.from({ length: n }, (_, i) => { const a = (i + 1) / n * Math.PI / 2; return [y0 + h * Math.sin(a) ** (2 / pw), Math.max(1e-4, r * Math.cos(a) ** (2 / pw))]; });
export const browProf = (n) => { const r = .0150, a = cap(0, r, 4).reverse().map(p => [r - p[0], p[1]]); for (let i = 0; i <= n; i++) { const u = i / n; a.push([r + u * (BROW - 2 * r), r * (1 + .22 * Math.sin(u * 3.14))]); } return [...a, ...cap(BROW - r, r, 4)]; };
