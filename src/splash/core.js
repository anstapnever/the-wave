// Water in the air: the common machine under every emitter.
// One idea: a splash is a piece of water that LEAVES the source little by little. Every bit of it has material coordinates (a = where along the source, q = when), and a start velocity that is a smooth
// noisy function of (a, q). While it holds together it is drawn as a sheet; holes open in it at T(a,q) (nuclei that grow until only threads are left), and exactly there and then the drops of the same
// (a, q) take over, slowed by the air according to their size. Noise in the velocity folds the drops into strands by itself, the way real spray is stranded.
// Light: all drops are splatted into a small 3D box, marched towards the sun and the sky; spray shades itself, thin places glow, thick ones are white and have a dark side.
import * as THREE from 'three'; import { SKYUV } from '../sky.js'; import { rng, ss } from '../lib/util.js';
export const KIND = { CROWN: 0, FAN: 1, BLADE: 2, HULL: 3, CONE: 4, JET: 5, TRACK: 6 };
const U = (v) => ({ value: v }), GX = 64, GY = 40, GZ = 64, AX = 8, AY = 5, NT = 9; // light box: 64 x 40 x 64, slices of y in an atlas of 8 x 5
// ---- tables
function noiseTex(n = 256) { const r = rng(4711), d = new Float32Array(n * n * 4); for (let c = 0; c < 4; c++) { let amp = .5; for (let o = 4; o <= 64; o *= 2) { const L = new Float32Array(o * o).map(() => r() * 2 - 1); for (let y = 0; y < n; y++) { const v = y / n * o, j = Math.floor(v), fy = v - j, sy = fy * fy * fy * (fy * (fy * 6 - 15) + 10); for (let x = 0; x < n; x++) { const u = x / n * o, i = Math.floor(u), fx = u - i, sx = fx * fx * fx * (fx * (fx * 6 - 15) + 10), i1 = (i + 1) % o, j1 = (j + 1) % o; const a = L[j * o + i], b = L[j * o + i1], e = L[j1 * o + i], f = L[j1 * o + i1]; d[(y * n + x) * 4 + c] += amp * 1.5 * (a + (b - a) * sx + (e - a) * sy + (a - b - e + f) * sx * sy); } } amp *= .56; } }
  const t = new THREE.DataTexture(d, n, n, THREE.RGBAFormat, THREE.FloatType); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; t.data_ = d; return t; }
// when does a hole reach this place: big early nuclei, many small late ones; what is left last is a web of threads
function openTex(nz, n = 384) { const r = rng(99), N = []; for (let i = 0; i < 70; i++) N.push([r(), r(), r() * .30, 2.6]); for (let i = 0; i < 330; i++) N.push([r(), r(), .22 + r() * .45, 5.2]); const d = new Float32Array(n * n * 4), T = new Float32Array(n * n); let mx = 0; const W = nz.data_;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const k = (((y / n * 256) | 0) * 256 + ((x / n * 256) | 0)) * 4, u = x / n + .022 * W[k], v = y / n + .022 * W[k + 1]; let b = 9; for (const q of N) { let dx = Math.abs(u - q[0]), dy = Math.abs(v - q[1]); dx -= Math.round(dx); dy -= Math.round(dy); const t = q[2] + Math.sqrt(dx * dx + dy * dy) * q[3]; if (t < b) b = t; } T[y * n + x] = b; if (b > mx) mx = b; }
  const hist = Float32Array.from(T).sort(), hi = hist[(n * n * .995) | 0], lo = hist[(n * n * .01) | 0]; for (let i = 0; i < n * n; i++) { T[i] = Math.max(0, Math.min(1.1, (T[i] - lo) / (hi - lo))); d[i * 4] = T[i]; } for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const i = y * n + x; d[i * 4 + 1] = (T[y * n + (x + 1) % n] - T[y * n + (x + n - 1) % n]) * n / 2; d[i * 4 + 2] = (T[((y + 1) % n) * n + x] - T[((y + n - 1) % n) * n + x]) * n / 2; }
  const t = new THREE.DataTexture(d, n, n, THREE.RGBAFormat, THREE.FloatType); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true;
  const w = new Float32Array(4096 * 4); let c = 0, g = 0; while (c < 4096 && g++ < 4e6) { const x = r(), y = r(), v = T[((y * n) | 0) * n + ((x * n) | 0)]; if (r() < v ** 2.6 + .02) { w.set([x, y, v, r()], c * 4); c++; } } const tw = new THREE.DataTexture(w, 64, 64, THREE.RGBAFormat, THREE.FloatType); tw.minFilter = tw.magFilter = THREE.NearestFilter; tw.needsUpdate = true; return [t, tw]; }

// ---- GLSL shared by drops and sheets
const LIB = `precision highp float; precision highp int; precision highp sampler2D;
uniform sampler2D tEv, tNz, tOp, tWeb, tPath, tSky, tBox, tSh; uniform int uE0; uniform float uT, uI, uDt, uDim, uShOn; uniform vec2 uRes; uniform vec3 uSC, uSD, uAmb, uBoxO, uBoxS; uniform mat4 uSM; uniform vec4 uGr, uRoom; uniform vec3 uRoomA, uRoomB, uRoomC, uWall, uLP[4], uLC[4];
const float TAU = 6.2831853;
uvec4 pcg(uvec4 v){ v = v*1664525u + 1013904223u; v.x += v.y*v.w; v.y += v.z*v.x; v.z += v.x*v.y; v.w += v.y*v.z; v ^= v >> 16u; v.x += v.y*v.w; v.y += v.z*v.x; v.z += v.x*v.y; v.w += v.y*v.z; return v; }
vec4 rnd(uint a, uint b, uint c){ return vec4(pcg(uvec4(a, b, c, 77u)) >> 8u)/16777216.; }
vec4 nz(vec2 u){ return textureLod(tNz, u, 0.); }
struct Ev { vec3 P; float t0; vec3 U; float dur; vec3 F; float fan; float V, el, dec, tur; float r0, sig, tb, sd; float W, cu, cv, aer; float mf, mS, mJ, frac; vec4 p; vec3 wind; float life; };
Ev ev(int e){ Ev E; vec4 q = texelFetch(tEv, ivec2(0,e), 0); E.P = q.xyz; E.t0 = q.w; q = texelFetch(tEv, ivec2(1,e), 0); E.U = q.xyz; E.dur = q.w; q = texelFetch(tEv, ivec2(2,e), 0); E.F = q.xyz; E.fan = q.w; q = texelFetch(tEv, ivec2(3,e), 0); E.V = q.x; E.el = q.y; E.dec = q.z; E.tur = q.w; q = texelFetch(tEv, ivec2(4,e), 0); E.r0 = q.x; E.sig = q.y; E.tb = q.z; E.sd = q.w; q = texelFetch(tEv, ivec2(5,e), 0); E.W = q.x; E.cu = q.y; E.cv = q.z; E.aer = q.w; q = texelFetch(tEv, ivec2(6,e), 0); E.mf = q.x; E.mS = q.y; E.mJ = q.z; E.frac = q.w; E.p = texelFetch(tEv, ivec2(7,e), 0); q = texelFetch(tEv, ivec2(8,e), 0); E.wind = q.xyz; E.life = q.w; return E; }
// flight with air drag ~ speed^2: the throw dies out as log(1+cVt)/c, the fall reaches its end speed sqrt(g/c), the wind takes over
void fly(vec3 p0, vec3 v, float c, float a, vec3 w, out vec3 p, out vec3 vel){ float V = length(v) + 1e-4, q = 1. + c*V*a; vec3 d = v/V; float vt = sqrt(9.81/c), x = 9.81*a/vt; p = p0 + d*log(q)/c; p.y -= vt*vt/9.81*(x + log(1. + exp(-2.*x)) - .69314718); vel = v/q; vel.y -= vt*tanh(x); float W = length(w) + .3, z = 1. + c*W*a*2.; p += w*(a - log(z)/(c*W*2.)); vel += w*(1. - 1./z); }
float drag(float r){ return .00022*(1. + .0003/r)/r; }
vec4 path(float u, float row){ return textureLod(tPath, vec2(u*(127./128.) + .5/128., row), 0.); }
`;
const LAUNCH = `
// where a bit of water leaves and how fast.  a, q: material coordinates 0..1; w: -1..1 across the thickness; n: its noise
void launch(Ev E, float a, float q, float w, out vec3 p0, out vec3 v, out vec4 n){ vec3 Y = vec3(0.,1.,0.), S = normalize(cross(Y, E.F) + vec3(1e-6,0.,0.)); float tau = q*E.dur, s = a*2.-1.;
#if KIND == 0
  // crown: a wall of water around a foot. U = lean (m/s, where the foot pushes), fan = how much more the front gets
  n = nz(vec2(a, E.sd + q*.10 + w*.015)); vec4 m = nz(vec2(a*3., E.sd*1.7 + q*.16 + w*.05)); float ph = a*TAU, fw = cos(ph)*E.fan; vec3 D = E.F*cos(ph) + S*sin(ph); float g = 1. + E.tur*(n.x*1.0 + m.x*.65); float sp = E.V*max(.15, g)*mix(1., E.dec, pow(q, .6))*max(.12, 1. + .55*fw); float el = E.el - .22*fw + .16*q + E.tur*(n.y*.38 + m.y*.24) + w*.07;
  p0 = E.P + (E.F*cos(ph)*E.p.x + S*sin(ph))*E.W*(1. + .55*sqrt(q) + .10*n.z) + D*w*.012; v = (D*cos(el) + Y*sin(el))*sp + E.U*(.6 + .5*n.w)*max(0., .35 + .65*cos(ph));
#elif KIND == 1
  // fan: a tongue thrown from a short line that itself moves with U (p.x = how much of U stays in the water)
  n = nz(vec2(a*.42 + E.sd, E.sd*3.1 + q*.13 + w*.03)); vec4 m = nz(vec2(a*1.37 + E.sd*2., E.sd + q*.21 + w*.07)); float th = s*E.fan + E.tur*(n.z*.30 + m.z*.22), g = 1. + E.tur*(n.x + m.x*.7), prof = 1. - .42*s*s; float sp = E.V*max(.12, g)*prof*mix(1., E.dec, pow(q, .7)); float el = E.el*(1. - .25*s*s) + E.tur*(n.y*.34 + m.y*.26) + w*E.p.y;
  vec3 D = E.F*cos(th) + S*sin(th); p0 = E.P + E.U*tau + S*s*E.W + Y*w*E.p.z; v = (D*cos(el) + Y*sin(el))*sp + E.U*E.p.x;
#elif KIND == 2
  // blade of a paddle wheel: water lifted and flung by a tip that goes round. P = axle at t0, U = speed of the axle, V = spin rad/s, el = first angle, p = {R, side speed, slip, height of the water}
  n = nz(vec2(a*.37 + E.sd, E.sd*2.3 + q*.45 + w*.05)); vec4 m = nz(vec2(a*1.21 + E.sd*2., E.sd + q*1.1 + w*.11)); float f = E.el + E.V*tau, g = 1. + E.tur*(n.x*.75 + m.x*.55), Rl = E.p.x*(1. - .24*abs(w) + .05*n.w); vec3 rad = -Y*sin(f) + E.F*cos(f), tg = -Y*cos(f) - E.F*sin(f); p0 = E.P + E.U*tau + rad*Rl + S*s*E.W*(1. + .25*abs(n.z)); p0.y = max(p0.y, E.p.w);
  v = E.U*(1. - E.p.z*.35) + (tg*(.80 + .20*w) + rad*(.24 + .20*m.w))*(E.V*Rl)*max(.1, g)*E.p.z + S*(s*abs(s)*E.p.y*(.6 + .8*abs(n.y)) + E.tur*E.V*(n.y*.35 + m.y*.35)); v += Y*E.tur*E.V*(n.z*.28 + m.z*.30);
#elif KIND == 3
  // float of a ship that ploughs the shallow. tPath: row 0 place + yaw, row 1 speed. P = {along from, along to, across}, F.y = which side the wall is thrown to, U = {up, out, forward} as shares of the ship's speed
  float side = E.F.y; vec4 A = path(q, .25), B = path(q, .75); float Vs = length(B.xz); vec3 Fw = vec3(B.x, 0., B.z)/max(Vs, .01); S = normalize(cross(Y, Fw));
  n = nz(vec2(a*.55 + E.sd, E.sd*2.9 + q*E.p.x + w*.02)); vec4 m = nz(vec2(a*1.9 + E.sd*2., E.sd + q*E.p.x*3.1 + w*.05)); float al = a*sqrt(a), g = 1. + E.tur*(n.x + m.x*.75), hit = 1. + E.p.y*exp(-q*E.dur/.10);
  p0 = A.xyz + Fw*mix(E.P.x, E.P.y, al) + S*(E.P.z + side*E.W) + S*side*abs(w)*.10; p0.y = 0.; float fall = mix(1., .34, al); v = (Y*E.U.x*max(.1, g)*fall + S*side*E.U.y*(1. + E.tur*(n.y*.9 + m.y*.7))*mix(1., .7, al) + Fw*(E.U.z*mix(1., .5, al) + E.tur*(n.z*.16 + m.z*.13)))*Vs*hit; v += (Y*.6 + S*side)*w*.03*Vs;
#elif KIND == 4
  // plume: F = axis, fan = half angle, w = place across it
  float ro = sqrt(abs(w)), ph = a*TAU; vec3 ax = normalize(E.F), t1 = normalize(cross(ax, vec3(.31,.17,.93))), t2 = cross(ax, t1); vec3 D = t1*cos(ph) + t2*sin(ph); vec2 cu = vec2(cos(ph), sin(ph))*ro; n = nz(cu*.16 + vec2(E.sd, E.sd*3.7 + q*.12)); vec4 m = nz(cu*.55 + vec2(E.sd*2.1 + q*.2, E.sd)); float th = E.fan*ro*(1. + .5*n.z), g = 1. + E.tur*(n.x + m.x*.8), sp = E.V*max(.08, g)*(1. - .38*ro*ro)*mix(1., E.dec, q);
  p0 = E.P + E.U*tau + D*ro*E.W; v = (ax*cos(th) + D*sin(th))*sp + E.U*E.p.x + (t1*(n.y+m.y*.8) + t2*(n.w+m.w*.8))*E.tur*E.V*.22;
#elif KIND == 5
  // hatch: row 0 of tPath = lower and upper edge of what is still open, speed, shut 0..1.   S runs along the opening, F goes in
  vec4 A = path(q, .25); float h = A.y - A.x, z01 = w*.5+.5; n = nz(vec2(a*.83 + E.sd, E.sd + q*E.p.x + z01*.13*h)); vec4 m = nz(vec2(a*2.7 + E.sd*2., E.sd*3. + q*E.p.x*2.6 + z01*.3*h)); float g = 1. + E.tur*(n.x + m.x*.7), slit = A.w;
  z01 = mix(z01*z01*.62, z01, max(slit, E.p.y)); p0 = E.P + S*s*E.W + Y*(A.x + h*clamp(z01 + (n.w*.34 + m.w*.16)*(1. - .75*slit), 0., 1.)); float el = E.el + (z01*2.-1.)*E.fan*slit + E.tur*(n.y*.30 + m.y*.26)*(.45 + .9*slit), th = s*E.fan*.55*slit + E.tur*(n.z*.22 + m.z*.18)*(.5+slit); v = (E.F*cos(el)*cos(th) + S*sin(th) + Y*sin(el))*A.z*max(.15, g);
#else
  // moving points that shed water: tPath = points x moments (place, flow)
  // p.y = 1: the points are an edge (in order), water leaves everywhere along it
  bool edge = E.p.y > .5; float np = E.V, k = edge ? a*(np-1.) : min(floor(a*np), np-1.); vec2 tc = vec2(q*(127./128.) + .5/128., (k+.5)/np); vec4 A = textureLod(tPath, tc, 0.), B = textureLod(tPath, tc + vec2(1./128., 0.), 0.), C = textureLod(tPath, tc - vec2(1./128., 0.), 0.); vec3 vs = (B.xyz - C.xyz)/max(1e-5, E.dur*2./127.); float ks = (edge ? a*E.cu : k*.618) + E.sd; n = nz(vec2(ks, tau*E.p.z + (edge ? 0. : k*.37))); vec4 m = nz(vec2(ks*(edge ? 4.3 : 3.1), tau*E.p.z*3.3 + (edge ? .4 : k*.71)));
  p0 = A.xyz + E.F*w*E.W; v = vs*E.p.x + E.U*max(.15, 1. + E.tur*(n.x+m.x)) + E.fan*vec3(n.y+m.y*.6, .5*n.z, n.w+m.w*.6); n.w = A.w; { vec4 G = nz(vec2(ks*.11 + tau*.05, tau*E.p.z*.23 + E.sd)), G2 = nz(vec2(k/np*1.7 + E.sd, tau*E.p.z*.41)); n.z = clamp(smoothstep(-.10, .55, G2.x + .45*G.y), .02, 1.); }
#endif
}
vec2 holeUV(Ev E, float a, float q){ return vec2(a*E.cu, q*E.cv) + vec2(E.sd*.37, E.sd*.71); }
float breakT(Ev E, vec2 h, float q, float To){ return E.tb*(.30 + 1.05*To)*mix(.38, 1., smoothstep(0., .30, q))*(1. + .55*nz(h*.21 + .3).x); }
`;
const LIGHT = `${SKYUV}
vec4 box1(vec3 g){ float y = clamp(g.y*${GY}. - .5, 0., ${GY - 1}.), y0 = floor(y); vec2 xz = clamp(g.xz, .5/${GX}., 1.-.5/${GX}.); vec4 r[2]; for (int i = 0; i < 2; i++) { float k = min(y0 + float(i), ${GY - 1}.); r[i] = textureLod(tBox, (vec2(mod(k, ${AX}.), floor(k/${AX}.)) + xz)/vec2(${AX}., ${AY}.), 0.); } return mix(r[0], r[1], y - y0); }
vec4 boxAt(vec3 p){ vec3 g = (p - uBoxO)/uBoxS; if (any(lessThan(g, vec3(0.))) || any(greaterThan(g, vec3(1.)))) return vec4(1., 1., 0., 0.); return box1(g); }
float sunSh(vec3 p){ if (uShOn < .5) return 1.; vec4 q = uSM*vec4(p, 1.); q.xyz /= q.w; if (q.x<.001||q.x>.999||q.y<.001||q.y>.999||q.z>1.) return 1.; return step(q.z-.002, dot(textureLod(tSh, q.xy, 0.), vec4(255./256., 255./65536., 255./16777216., 1./16777216.))); }
// what a drop sees in direction d from p: sky, sea, or (uRoom.w > 0) a dark room with one bright opening
vec3 env(vec3 p, vec3 d, float lod){ vec3 c; if (d.y >= 0.) c = sky(tSky, d, lod); else { float f = .04 + .90*pow(1. + d.y, 5.); c = mix(uAmb*vec3(.055,.078,.078), sky(tSky, vec3(d.x, -d.y, d.z), lod + 1.), f); }
  if (uWall.y > 0.) { float el = abs(d.y)/max(.02, length(d.xz)); c = mix(c, uAmb*vec3(.33,.36,.355)*(d.y > 0. ? 1. : .45), uWall.y*smoothstep(uWall.x*1.12, uWall.x*.90, el)*smoothstep(.10, -.18, d.z)); }
  if (uRoom.w > 0.) { vec3 room = uRoomC*(.6 + .4*d.y); float k = dot(uRoom.xyz, d); if (k < -1e-3) { float t = dot(uRoomA - p, uRoom.xyz)/k; vec3 h = p + d*t - uRoomA; vec3 ax = normalize(cross(vec3(0.,1.,0.), uRoom.xyz)); vec2 e = abs(vec2(dot(h, ax), h.y))/uRoomB.xy; float in_ = smoothstep(1.12, .88, e.x)*smoothstep(1.12, .88, e.y)*step(0., t); room = mix(room, c, in_); } for (int i = 0; i < 4; i++) { vec3 l = uLP[i] - p; float r2 = dot(l, l) + .02, s = max(0., dot(l, d)/sqrt(r2)), e = lod < 3.6 ? 420. : lod < 4.6 ? 60. : 5.; room += uLC[i]*(pow(s, e)*(e + 1.)*.12 + .04)/r2; } c = room; } return c; }
// water full of air / a dense cloud of drops: white that has already seen many bounces
vec3 milk(vec3 p, vec4 L, float sh, float c, float up){ vec3 A = uAmb*(1. - .30*uWall.y*min(1., uWall.x)); if (uRoom.w > 0.) { vec3 o = p - uRoomA; float k = max(.12, dot(o, uRoom.xyz)); A = uRoomC*1.6 + uAmb*min(.55, uRoomB.x*uRoomB.y*4./(3.1416*(dot(o, o) + .3))*(.35 + .65*k/length(o + vec3(0.,0.,.001)))); for (int i = 0; i < 4; i++) { vec3 l = uLP[i] - p; A += uLC[i]*.12/(dot(l, l) + .05); } } return A*(.17 + .64*L.y)*(.80 + .20*up)*vec3(.985,1.,.995) + uSC*(.07 + .34*pow(.5 + .5*c, 5.))*L.x*sh; }
`;
const DROP_VS = `#define KIND __K
${LIB} ${LIGHT} ${LAUNCH} uniform int uNP; uniform vec3 cam_; flat out vec3 vC; flat out vec4 vA; out vec2 vQ; flat out vec3 vP; flat out vec4 vL;
void main(){
#ifdef SPLAT
  int tri = gl_VertexID, cn = 0;
#else
  int tri = gl_VertexID/3, cn = gl_VertexID - tri*3;
#endif
  int e = uE0 + tri/uNP; uint j = uint(tri - (tri/uNP)*uNP); gl_Position = vec4(2.,2.,2.,1.); vC = vec3(0.); vA = vec4(0.); vQ = vec2(0.); vP = vec3(0.); vL = vec4(0.);
  Ev E = ev(e); uint se = uint(e)*7919u + uint(E.sd*1000.); vec4 r1 = rnd(j, se, 1u); if (r1.w > E.frac) return; vec4 r2 = rnd(j, se, 2u), r3 = rnd(j, se, 3u); bool mist = r1.x < E.mf; float a, q, To, w = r2.x*2.-1.;
#if KIND == 6
  a = r2.y; q = r2.z; To = r2.w; vec2 h = vec2(0.);
#else
  { uint k = uint(r2.y*4095.99); vec4 wp = texelFetch(tWeb, ivec2(int(k & 63u), int(k >> 6u)), 0); vec2 so = vec2(E.sd*.37, E.sd*.71); if (mist) wp.xyz = vec3(r3.xy, .5*r3.z); vec2 c = vec2(fract(wp.x - so.x), fract(wp.y - so.y)); a = (c.x + floor(r2.z*E.cu))/E.cu; q = (c.y + floor(r2.w*E.cv))/E.cv; To = wp.z; }
  vec2 h = holeUV(E, a, q);
#endif
  float ag = uT - E.t0 - q*E.dur; if (ag < 0. || ag > E.life) return;
#if KIND == 2
  if (r3.w > .06 + .94*pow(1.-q, 1.6)) return;
#elif KIND == 3
  if (r3.w > mix(1., .22, a)) return;
#endif
  vec3 p0, v, p, vel; vec4 n; launch(E, a, q, w, p0, v, n);
#if KIND != 6
  if (r1.z > .94) v *= 1.15 + .75*r1.y*r1.y;
#endif
#if KIND == 6
  if (r3.w > n.w*(E.mf > 0. ? n.z : 1.)) return; float tb = 0.;
#else
  float tb = breakT(E, h, q, To); if (r3.w < .10 || mist) tb *= r3.x*.7;
#endif
  if (ag < tb) return; float ab = ag - tb; fly(p0, v, .045, tb, vec3(0.), p, vel); float V0 = length(v);
  float g1 = sqrt(-2.*log(max(r3.y, 1e-4)))*cos(TAU*r3.z), r = E.r0*exp(E.sig*g1 - .15*E.sig*E.sig); r = clamp(r, .00015, min(E.r0*7., .010 + E.r0*1.3)); vec3 rd = normalize(vec3(r1.y, r1.z, r2.x) - .5 + 1e-4); 
#if KIND == 6
  vel += rd*E.fan*.22*(.3 + r3.x);
#else
  vel += rd*(E.tur*V0*.10 + .22)*(.3 + r3.x);
#endif
  vec3 pb = p, vb = vel; float c = mist ? mix(.9, 3.2, r3.y)*min(1., .03/E.mJ) : drag(r); c /= 1. + E.aer*1.5;
#if KIND == 4
  { vec4 z = nz(vec2(a*2.6 + E.sd, w*.31 + q*.9 + E.sd*1.7)); float b = clamp(.42 + z.x*1.25 + z.y*.5, 0., 1.); if (mist) c *= mix(.09, .9, b*b)*(.8 + .4*r3.x); vel *= 1.12 - .5*b; vb = vel; }
#endif
 
  fly(pb, vb, c, ab, E.wind, p, vel); if (ab > 0. && dot(uGr.xyz, p) - uGr.w < 0.) return;
  float fade = smoothstep(E.life, E.life*.72, ag);
  vec3 ctr = p; float sg = 0.; if (mist) { sg = E.mJ*(1. + 2.2*sqrt(ab/max(.12, E.life*.4))); p += (nz(vec2(a*2.3 + E.sd, q*1.9 + ab*.09)).xyz)*ab*(.25 + .06*V0)*.8; vec4 x = rnd(j, se, 100u + uint(uI)), y = rnd(j, se, 9000u + uint(uI)); vec2 g = sqrt(-2.*log(max(x.xy, 1e-5))); ctr = p; p += sg*vec3(g.x*cos(TAU*x.z), g.y*cos(TAU*x.w), g.x*sin(TAU*x.z));
#if KIND == 6
  p += vel*(y.x - .5)*.16;
#endif
  if (dot(uGr.xyz, p) - uGr.w < 0.) return; }
#ifdef SPLAT
  // into the light box: one point, one cell
  { vec3 g = (p + (rnd(j, se, 50u).xyz - .5)*uBoxS/vec2(${GX}., ${GY}.).xyx - uBoxO)/uBoxS; if (any(lessThan(g, vec3(0.))) || any(greaterThanEqual(g, vec3(1.)))) return; float k = floor(g.y*${GY}.); vec2 u = (vec2(mod(k, ${AX}.), floor(k/${AX}.)) + (floor(g.xz*vec2(${GX}., ${GZ}.)) + .5)/vec2(${GX}., ${GZ}.))/vec2(${AX}., ${AY}.); gl_Position = vec4(u*2.-1., 0., 1.); gl_PointSize = 1.; vA = vec4((mist ? E.mS*fade : 3.14159*r*r)*float(SPLAT)*(KIND == 4 ? .29 : 1.)); return; }
#endif
  vec4 m = viewMatrix*vec4(p, 1.); float z = -m.z; if (z < .30) return; float px = projectionMatrix[1][1]*uRes.y*.5/z; float rm, cov;
  if (mist) { float A = E.mS*px*px/3.14159*fade; rm = clamp(sg*px*.03, .75, 1.7); cov = A/(rm*rm); } else { float rp = r*px; rm = max(rp, .62); cov = rp*rp/(rm*rm)*fade; } if (cov > 1.) { rm *= sqrt(cov); cov = 1.; }
#if KIND == 6
  if (mist) rm = min(rm, 2.4);
#endif
  if (rnd(j, se, 20000u + uint(uI)).x > cov) return;
  // stretched along its way: young water is a thread, and it moves while this exposure is open
  vec2 sv = (viewMatrix*vec4(vel, 0.)).xy; float vl = length(sv) + 1e-4; vec2 dr = sv/vl, no = vec2(-dr.y, dr.x); float el = mist ? 1. : 1. + E.p.w*exp(-ab/.07)*r3.x, st = .5*vl*uDt*px, mj = rm*el + st*1.9, mn = rm/sqrt(el)*mix(1., .74, smoothstep(.5, 2.5, st/rm)); vec2 o = cn == 0 ? vec2(0., 2.) : cn == 1 ? vec2(-1.7320508, -1.) : vec2(1.7320508, -1.); m.xy += (dr*o.y*mj + no*o.x*mn)/px; vQ = o; gl_Position = projectionMatrix*m;
  vec3 V = normalize(p - cam_); float cs = dot(V, uSD), sh = sunSh(p); vec4 L = boxAt(ctr); vec3 one = .5*(env(p, normalize(V + vec3(0.,.80,0.)), 5.) + env(p, normalize(V - vec3(0.,.80,0.)), 5.))*.80 + env(p, normalize(vec3(-V.x*.35, .8, -V.z*.35)), 6.)*.12 + uSC*(.02 + .42*pow(max(cs, 0.), 7.))*L.x*sh;
  vec3 mk = milk(ctr, L, sh, cs, .5); float dn = 1. - exp(-L.z*.55); dn = max(dn, max(E.aer*.75, mist ? .55 : 0.)); vC = mix(one, mk, dn)*uDim; vA = vec4(mist ? 0. : rm, dn, sh*L.x, r3.x); vP = p; vL = vec4(V, L.y); }`;
const DROP_FS = `${LIB} ${LIGHT} uniform vec3 cam_; flat in vec3 vC; flat in vec4 vA; in vec2 vQ; flat in vec3 vP; flat in vec4 vL; out vec4 o_;
void main(){ float r2 = dot(vQ, vQ); if (r2 > 1.) discard; vec3 c = vC; if (vA.x > 1.5) { vec3 V = vL.xyz, rt = normalize(cross(V, vec3(0.,1.,0.))), up = cross(rt, V); float z = sqrt(1.-r2); vec2 qq = vQ + .10*vec2(sin(vA.w*50. + vQ.y*3.), cos(vA.w*70. + vQ.x*3.)); vec3 N = normalize(rt*qq.x + up*qq.y - V*z); vec3 T = refract(V, N, .75); T = normalize(T - N*.55); vec3 R = reflect(V, N); float F = .025 + .95*pow(1.-z, 5.); vec3 k = mix(env(vP, T, 3.5)*.92, env(vP, R, 3.), F) + uSC*vA.z*(pow(max(0., dot(N, normalize(uSD - V))), 260.)*3. + .30*pow(max(0., dot(T, uSD)), 14.)); c = mix(c, mix(k*uDim, c, vA.y*.8), smoothstep(1.5, 2.6, vA.x)); } o_ = vec4(max(c, 0.), .0); }`;
const SHEET_VS = `#define KIND __K
${LIB} ${LAUNCH} out vec3 vP, vN; out vec2 vH, vM; out vec3 vT; flat out int vE;
vec3 at(Ev E, float a, float q, float ag){ vec3 p0, v, p, vl; vec4 n; launch(E, a, q, 0., p0, v, n); fly(p0, v, .045, max(0., ag), vec3(0.), p, vl); return p; }
void main(){ int e = uE0 + gl_InstanceID; Ev E = ev(e); vE = e; float el = uT - E.t0; gl_Position = vec4(2.,2.,2.,1.); vP = vN = vT = vec3(0.); vH = vM = vec2(0.); if (el <= 0. || el > E.life) return; float qm = min(1., el/E.dur), a = position.x, q = position.y*qm, ag = el - q*E.dur;
  vec3 p = at(E, a, q, ag); float da = .006, dq = .012; float s = q > .5 ? -1. : 1.; vec3 A = (at(E, a + da, q, ag) - p)/da, Q = (at(E, a, q + s*dq, ag - s*dq*E.dur) - p)/(s*dq); vN = cross(A, Q); vT = vec3(length(vN), ag, q); vN = normalize(vN + vec3(0., 1e-7, 0.)); vP = p; vH = holeUV(E, a, q); vM = vec2(a, q); gl_Position = projectionMatrix*viewMatrix*vec4(p, 1.); }`;
const SHEET_FS = `#define KIND __K
${LIB} ${LIGHT} ${LAUNCH} uniform vec3 cam_; uniform mat4 viewMatrix; uniform sampler2D tBg; in vec3 vP, vN; in vec2 vH, vM; in vec3 vT; flat in int vE; out vec4 o_;
void main(){ if (dot(uGr.xyz, vP) - uGr.w < -.05) discard; Ev E = ev(vE); vec4 T = texture(tOp, vH); float tb = breakT(E, vH, vM.y, T.r), m = (tb - vT.y)/E.tb;
#if KIND != 0
  m -= .55*smoothstep(.10, .0, min(vM.x, 1.-vM.x));
#endif
  if (m < 0.) discard; vec3 V = normalize(vP - cam_), N = normalize(vN); if (dot(N, V) > 0.) N = -N;
  // rims are thick, the skin between them is wavy
  vec4 w1 = texture(tNz, vH*.55 + vec2(0., vT.y*.25)), w2 = texture(tNz, vH*vec2(2.1, .8) - vec2(0., vT.y*.4)); float rim = exp(-m*m/.0065), H = rim*.9 + (w1.x*.55 + w2.x*.30)*(.6 + .8*E.tur); vec3 px = dFdx(vP), py = dFdy(vP), r1 = cross(py, N), r2 = cross(N, px); float det = dot(px, r1); vec3 g = sign(det)*(dFdx(H)*r1 + dFdy(H)*r2); vec3 B = normalize(abs(det)*N - g*.0055*(1. + 6.*E.aer)); float gl = length(B - N); B = normalize(mix(N, B, min(1., 1.1/max(.4, gl)))); if (dot(B, V) > -.05) B = normalize(B - V*(dot(B, V) + .05));
  float nv = max(.02, -dot(B, V)), F = .035 + .93*pow(1.-nv, 5.); vec3 d = mat3(viewMatrix)*(B - N); vec2 uv = gl_FragCoord.xy/uRes + d.xy*.030; vec3 bg = texture(tBg, clamp(uv, .001, .999)).rgb; vec3 rf = refract(V, B, .75); rf = normalize(rf + (B - N)*.5); bg = mix(bg, env(vP, rf, 4.), clamp(rim*.55 + .5*smoothstep(.35, .9, gl), 0., .85)); vec3 R = reflect(V, B);
  vec4 L = boxAt(vP); float sh = sunSh(vP), c = dot(V, uSD); vec3 col = mix(bg*vec3(.955,.975,.97), env(vP, R, 3.5), F); col += uSC*L.x*sh*(pow(max(0., dot(B, normalize(uSD - V))), 70.)*.55 + (.03 + .30*rim)*pow(max(0., c), 6.));
  // air: threads drawn along the flow, and the rims full of bubbles
  float st = texture(tNz, vec2(vH.x*1.9 + w1.y*.10, vH.y*.42)).y*.6 + texture(tNz, vec2(vH.x*5.1, vH.y*.9)).z*.5, wh = clamp(E.aer*smoothstep(.30 - .75*E.aer, .75, st + .25) + rim*(.10 + .55*E.aer) + E.aer*.25*smoothstep(0., .4, vT.y/E.tb*.2), 0., 1.); col = mix(col, milk(vP, L, sh, c, max(0., B.y)), wh); o_ = vec4(max(col, 0.)*uDim, .0); }`;
const LIGHT_FS = `precision highp float; precision highp sampler2D; uniform sampler2D tA; uniform vec3 uBoxS, uSD; uniform float uK; out vec4 o_;
float dn(vec3 g){ if (any(lessThan(g, vec3(0.))) || any(greaterThanEqual(g, vec3(1.)))) return 0.; float y = g.y*${GY}. - .5, k0 = floor(y), f = y - k0, s = 0.; for (int i = 0; i < 2; i++) { float k = clamp(k0 + float(i), 0., ${GY - 1}.); vec2 xz = clamp(g.xz, .5/${GX}., 1.-.5/${GX}.); s += (i == 0 ? 1.-f : f)*textureLod(tA, (vec2(mod(k, ${AX}.), floor(k/${AX}.)) + xz)/vec2(${AX}., ${AY}.), 0.).r; } return s; }
float od(vec3 g, vec3 d, float ext){ float s = 0., t = .012*ext, st = .022*ext; for (int i = 0; i < 9; i++) { s += dn(g + d*(t + .5*st)/uBoxS)*st; t += st; st *= 1.42; } return s*uK; }
void main(){ vec2 c = floor(gl_FragCoord.xy); vec2 sl = floor(c/vec2(${GX}., ${GZ}.)); float k = sl.x + sl.y*${AX}.; vec2 xz = (c - sl*vec2(${GX}., ${GZ}.) + .5)/vec2(${GX}., ${GZ}.); vec3 g = vec3(xz.x, (k+.5)/${GY}., xz.y); float ext = max(uBoxS.x, max(uBoxS.y, uBoxS.z)); float s = exp(-.50*od(g, uSD, ext)); s = .90*s + .10*exp(-.12*od(g, uSD, ext));
  float a = exp(-.78*od(g, vec3(0.,1.,0.), ext))*.34; for (int i = 0; i < 4; i++) { float p = float(i)*1.5708 + .6; a += exp(-.78*od(g, normalize(vec3(cos(p), .62, sin(p))), ext))*.165; } float d = 0.; for (int z = -1; z <= 1; z++) for (int x = -1; x <= 1; x++) d += dn(g + vec3(float(x)/${GX}., 0., float(z)/${GZ}.))*(x == 0 ? 2. : 1.)*(z == 0 ? 2. : 1.)/16.; o_ = vec4(s, a, d*uK*.55, 1.); }`;
const SPLAT_FS = `precision highp float; flat in vec4 vA; flat in vec3 vC; flat in vec3 vP; flat in vec4 vL; in vec2 vQ; out vec4 o_; void main(){ o_ = vec4(vA.x, 0., 0., 1.); }`;

export function createCore({ scene }) {
  const V3 = (...a) => new THREE.Vector3(...a), tNz = noiseTex(), [tOp, tWeb] = openTex(tNz), white = new THREE.DataTexture(new Float32Array([0, 0, 0, 1]), 1, 1, THREE.RGBAFormat, THREE.FloatType); white.needsUpdate = true;
  const group = new THREE.Group(); group.name = 'splash'; scene.add(group); const HF = { type: THREE.HalfFloatType, format: THREE.RGBAFormat, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter }, boxA = new THREE.WebGLRenderTarget(GX * AX, GZ * AY, HF), boxB = new THREE.WebGLRenderTarget(GX * AX, GZ * AY, HF);
  const C = { tNz: U(tNz), tOp: U(tOp), tWeb: U(tWeb), tSky: U(null), tBox: U(boxB.texture), tSh: U(null), tBg: U(null), uT: U(0), uI: U(0), uDt: U(.0002), uDim: U(1), uShOn: U(0), uRes: U(new THREE.Vector2(1920, 1080)), uSC: U(V3()), uSD: U(V3(0, 1, 0)), uAmb: U(V3(1, 1, 1)), uBoxO: U(V3()), uBoxS: U(V3(1, 1, 1)), uSM: U(new THREE.Matrix4()), cam_: U(V3()), uRoom: U(new THREE.Vector4()), uRoomA: U(V3()), uRoomB: U(V3(1, 1, 1)), uRoomC: U(V3()), uWall: U(V3()), uLP: U([V3(), V3(), V3(), V3()]), uLC: U([V3(), V3(), V3(), V3()]) };
  const fields = [], qs = new THREE.Scene(), qm = new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, depthTest: false, depthWrite: false, vertexShader: 'in vec3 position; void main(){ gl_Position = vec4(position.xy, 0., 1.); }', fragmentShader: LIGHT_FS, uniforms: { tA: U(boxA.texture), uBoxS: C.uBoxS, uSD: C.uSD, uK: U(1) } }), qq = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), qm), qc = new THREE.Camera(); qq.frustumCulled = false; qs.add(qq); const splat = new THREE.Scene();
  // ---- a kind of splash with all its events: one draw for the drops, one for the sheets
  function field({ kind, np, sheet = null, path = null, ground = [0, 1, 0, -.012], room = null, name = '' }) {
    const F = { kind, np, ev: [], n: 0, name, tPath: U(path || white), uE0: U(0), tEv: U(null), uGr: U(new THREE.Vector4(...ground)), dirty: true, on: false, maxLife: 0 };
    const un = { ...C, tEv: F.tEv, tPath: F.tPath, uE0: F.uE0, uNP: U(np), uGr: F.uGr }, vs = DROP_VS.replace('__K', kind), noG = () => { const g = new THREE.BufferGeometry(); g.setDrawRange(0, 0); g.boundingSphere = new THREE.Sphere(V3(), 1e9); return g; };
    const m = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: vs, fragmentShader: DROP_FS, uniforms: un, side: THREE.DoubleSide }); F.drops = new THREE.Mesh(noG(), m); F.drops.renderOrder = -20;
    const ms = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: vs.replace('#define KIND', '#define SPLAT 6\n#define KIND'), fragmentShader: SPLAT_FS, uniforms: un, depthTest: false, depthWrite: false, transparent: true, blending: THREE.CustomBlending, blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor }); F.pts = new THREE.Points(noG(), ms); F.pts.frustumCulled = false; splat.add(F.pts);
    if (sheet) { const [na, nq] = sheet, g = new THREE.InstancedBufferGeometry(), P = new Float32Array(na * nq * 2), I = new Uint32Array((na - 1) * (nq - 1) * 6); let c = 0; for (let j = 0; j < nq; j++) for (let i = 0; i < na; i++) { P[c++] = i / (na - 1); P[c++] = j / (nq - 1); } c = 0; for (let j = 0; j < nq - 1; j++) for (let i = 0; i < na - 1; i++) { const a = j * na + i; I[c++] = a; I[c++] = a + 1; I[c++] = a + na; I[c++] = a + 1; I[c++] = a + na + 1; I[c++] = a + na; } g.setAttribute('position', new THREE.BufferAttribute(P, 2)); g.setIndex(new THREE.BufferAttribute(I, 1)); g.instanceCount = 0; g.boundingSphere = new THREE.Sphere(V3(), 1e9);
      F.sheet = new THREE.Mesh(g, new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: SHEET_VS.replace('__K', kind), fragmentShader: SHEET_FS.replace('__K', kind).replace('uniform mat4 viewMatrix;', ''), uniforms: un, side: THREE.DoubleSide })); F.sheet.renderOrder = -10; }
    for (const o of [F.drops, F.sheet]) if (o) { o.frustumCulled = false; o.userData.late = true; o.layers.set(1); o.visible = false; o.castShadow = o.receiveShadow = false; group.add(o); }
    F.add = (o) => { F.ev.push(o); F.dirty = true; return o; };
    F.build = () => { F.dirty = false; F.ev.sort((a, b) => a.t0 - b.t0); const n = Math.max(1, F.ev.length), d = new Float32Array(NT * n * 4); F.maxLife = 0; F.ev.forEach((e, i) => { const w = e.wind || [0, 0, 0]; d.set([...e.P, e.t0, ...e.U, e.dur, ...e.F, e.fan ?? 0, e.V, e.el ?? 0, e.dec ?? 1, e.tur ?? .4, e.r0, e.sig ?? .5, e.tb ?? .1, e.sd, e.W, e.cu ?? 1, e.cv ?? 1, e.aer ?? 0, e.mf ?? 0, e.mS ?? 0, e.mJ ?? .02, e.frac ?? 1, ...(e.p || [0, 0, 0, 0]), ...w, e.life], i * NT * 4); F.maxLife = Math.max(F.maxLife, e.life + e.dur); }); F.tEv.value?.dispose(); const t = new THREE.DataTexture(d, NT, n, THREE.RGBAFormat, THREE.FloatType); t.minFilter = t.magFilter = THREE.NearestFilter; t.needsUpdate = true; F.tEv.value = t; };
    fields.push(F); return F; }
  // ---- before the first drop of an exposure: light box and a picture of what is behind
  let R0 = null, bg = null, need = false; const anchor = (o, f) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(9), 3)); const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false })); m.frustumCulled = false; m.userData.late = true; m.layers.set(1); m.renderOrder = o; m.onBeforeRender = f; m.visible = false; group.add(m); return m; }; const vp = new THREE.Vector4();
  const a0 = anchor(-1000, (R, s, cam) => { R0 = R; C.cam_.value.setFromMatrixPosition(cam.matrixWorld); R.getCurrentViewport(vp); C.uRes.value.set(vp.z, vp.w); const sun = lamp(); C.uShOn.value = 0; if (sun?.shadow?.map) { C.tSh.value = sun.shadow.map.texture; C.uSM.value.copy(sun.shadow.matrix); C.uShOn.value = 1; } if (!need) return; need = false; const rt = R.getRenderTarget(), ac = R.autoClear, sa = R.shadowMap.autoUpdate, cc = new THREE.Color(), ca = R.getClearAlpha(); R.getClearColor(cc); R.autoClear = false; R.shadowMap.autoUpdate = false; R.setRenderTarget(boxA); R.setClearColor(0, 0); R.clear(true, false, false); R.render(splat, qc); R.setRenderTarget(boxB); R.render(qs, qc); R.setRenderTarget(rt); R.setClearColor(cc, ca); R.autoClear = ac; R.shadowMap.autoUpdate = sa; });
  const snap = (R) => { const w = vp.z, h = vp.w; if (!bg || bg.image.width !== w || bg.image.height !== h) { bg?.dispose(); bg = new THREE.FramebufferTexture(w, h); bg.type = THREE.HalfFloatType; bg.format = THREE.RGBAFormat; bg.minFilter = bg.magFilter = THREE.LinearFilter; bg.generateMipmaps = false; C.tBg.value = bg; } R.copyFramebufferToTexture(bg); }; const a1 = anchor(-15, snap), a2 = anchor(-11, snap), extras = [];
  let L = null; const lamp = () => L || (L = scene.children.find(o => o.isDirectionalLight && o.castShadow)); let lt = null, ld = 1 / 48 / 48;
  const lo = [0, 0, 0], hi = [0, 0, 0];
  function update(t, i, K, n = 0) { let any = false, sh = false; for (let k = 0; k < 3; k++) { lo[k] = 1e9; hi[k] = -1e9; }
    for (const F of fields) { if (F.dirty) F.build(); const E = F.ev; if (F.win && (t < F.win[0] || t >= F.win[1])) { F.on = false; F.drops.visible = F.pts.visible = false; if (F.sheet) F.sheet.visible = false; continue; } let a = 0, b = 0; while (a < E.length && E[a].t0 < t - F.maxLife) a++; b = a; while (b < E.length && E[b].t0 <= t) b++; const m = b - a; F.on = m > 0; F.uE0.value = a; F.drops.visible = F.on; F.pts.visible = F.on; F.drops.geometry.setDrawRange(0, m * F.np * 3); F.pts.geometry.setDrawRange(0, m * F.np); if (F.sheet) { F.sheet.visible = F.on; F.sheet.geometry.instanceCount = m; sh = sh || F.on; } if (!F.on) continue; any = true;
      for (let j = a; j < b; j++) { const e = E[j], u = t - e.t0; if (u > e.life + e.dur) continue; const B = e.box(u); for (let k = 0; k < 3; k++) { if (B[k] < lo[k]) lo[k] = B[k]; if (B[k + 3] > hi[k]) hi[k] = B[k + 3]; } } }
    let ex = false; for (const x of extras) if (x.on(t, K)) { ex = true; for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], x.box[k]); hi[k] = Math.max(hi[k], x.box[k + 3]); } } any = any || ex; a0.visible = any; a1.visible = sh || ex; a2.visible = ex && sh; const dt = lt === null ? 1 : Math.abs(t - lt); if (n) ld = (K.shutter ?? .5) / 24 / n; else if (dt > 1e-7 && dt < .011) ld = dt; lt = t; if (!any) return; C.uT.value = t; C.uI.value = i % 4096; C.uDt.value = ld; C.uDim.value = K.dropK ?? 1; C.tSky.value = K.sky.tex; C.uAmb.value.fromArray(K.sky.avg); C.uSC.value.fromArray(K.col); C.uSD.value.fromArray(K.dir).normalize();
    { const w = K.wave, e = w && w.H > 1 ? w.H * .95 / Math.max(120, (lo[2] + hi[2]) / 2 - w.zc) : 0; C.uWall.value.set(e, ss(.02, .10, e) * (w && w.zc < (lo[2] + hi[2]) / 2 ? 1 : 0), 0); } const rm = K.splashRoom; if (rm) { C.uRoom.value.set(...rm.n, 1); C.uRoomA.value.fromArray(rm.c); C.uRoomB.value.set(rm.half[0], rm.half[1], 1); C.uRoomC.value.fromArray(rm.dark); const ls = [...(rm.lamps || K.lights || [])].sort((a, b) => Math.max(...b.col) - Math.max(...a.col)); for (let j = 0; j < 4; j++) { const l = ls[j]; if (l) { C.uLP.value[j].fromArray(l.pos); { const g = (l.col[0] + l.col[1] + l.col[2]) / 3; C.uLC.value[j].set(...l.col.map(v => (g * .72 + v * .28) * .62)); } } else C.uLC.value[j].set(0, 0, 0); } } else C.uRoom.value.w = 0;
    if (i % 8 === 0 || dt > .011) { need = true; if (hi[0] > lo[0]) { C.uBoxO.value.set(lo[0], lo[1], lo[2]); C.uBoxS.value.set(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]); } const s = C.uBoxS.value; qm.uniforms.uK.value = GX * GY * GZ / (s.x * s.y * s.z) / 6; } }
  return { group, field, fields, update, C, extras, glsl: { LIB, LIGHT } };
}
