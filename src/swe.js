// The shallow sea near the camera is SIMULATED: shallow-water equations (depth, flow, foam) on the graphics card, second order (MUSCL + HLLC, Heun), fixed small steps.
// Boots, floats, blades and falling water push it; wakes, bores, eddies and foam that drifts with the flow come out by themselves.
// The result is still a pure function of time: a shot always starts from its own beginning and is stepped to the asked moment (going on from the last frame when it can).
//   spec = { c:[x,z] middle, L metres, N cells, sub steps per 1/48 s, D depth, flow:[vx,vz], pre seconds before the cut, fric, tau (life of foam), bodies(t)->[[x,z,r,vx,vz,k]], sources(t)->[[x,z,r,vol m3/s,vx,vz,foam/s]] }
import * as THREE from 'three';
const NB = 48, HALF = 1 / 48, U = (v) => ({ value: v });
const VS = 'in vec3 position; void main(){ gl_Position = vec4(position.xy, 0., 1.); }';
export function createSwe(R) {
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2)), qc = new THREE.Camera(); quad.frustumCulled = false; const v4 = () => Array.from({ length: NB }, () => new THREE.Vector4());
  const go = (m, rt) => { quad.material = m; R.setRenderTarget(rt); R.render(quad, qc); };
  const mat = (fs, u) => new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: VS, fragmentShader: 'precision highp float; precision highp sampler2D; layout(location=0) out vec4 o;\n' + fs, uniforms: u, depthTest: false, depthWrite: false });
  const init = mat('uniform float uD; uniform vec2 uFl; void main(){ o = vec4(uD, uD*uFl, 0.); }', { uD: U(.18), uFl: U(new THREE.Vector2()) });
  const C = { tS: U(null), tO: U(null), uN: U(1024), uDx: U(.04), uDt: U(.003), uMix: U(0), uD: U(.18), uFl: U(new THREE.Vector2()), uFr: U(.012), uTau: U(2), uNu: U(.02), uC: U(new THREE.Vector2()), uB: U(v4()), uB2: U(v4()), uNB: U(0), uS: U(v4()), uS2: U(v4()), uNS: U(0) };
  const step = mat(`uniform sampler2D tS, tO; uniform float uDx, uDt, uMix, uD, uFr, uTau, uNu; uniform int uN, uNB, uNS; uniform vec2 uFl, uC; uniform vec4 uB[${NB}], uB2[${NB}], uS[${NB}], uS2[${NB}]; const float G = 9.81;
    vec4 P(ivec2 p){ vec4 s = texelFetch(tS, clamp(p, ivec2(0), ivec2(uN-1)), 0); float h = max(s.x, .002); return vec4(h, s.yzw/h); }
    vec4 lim(vec4 a, vec4 b){ vec4 c = .5*(a+b), s = sign(a); return step(0., a*b)*s*min(min(abs(a)*1.7, abs(b)*1.7), abs(c)); }
    // flux through a face; .y is the speed across it
    vec4 flux(vec4 l, vec4 r){ l.x = max(l.x, .002); r.x = max(r.x, .002); float cl = sqrt(G*l.x), cr = sqrt(G*r.x), us = .5*(l.y+r.y) + cl - cr, cs = max(0., .5*(cl+cr) + .25*(l.y-r.y)); float sl = min(l.y-cl, us-cs), sr = max(r.y+cr, us+cs); vec2 ql = vec2(l.x, l.x*l.y), qr = vec2(r.x, r.x*r.y), fl = vec2(ql.y, ql.y*l.y + .5*G*l.x*l.x), fr = vec2(qr.y, qr.y*r.y + .5*G*r.x*r.x);
      vec2 f = sl >= 0. ? fl : sr <= 0. ? fr : (sr*fl - sl*fr + sl*sr*(qr-ql))/(sr-sl); vec2 t = f.x > 0. ? l.zw : r.zw; return vec4(f, f.x*t); }
    void main(){ ivec2 p = ivec2(gl_FragCoord.xy); ivec2 X = ivec2(1,0), Y = ivec2(0,1); vec4 c = P(p), w1 = P(p-X), w2 = P(p-2*X), e1 = P(p+X), e2 = P(p+2*X), s1 = P(p-Y), s2 = P(p-2*Y), n1 = P(p+Y), n2 = P(p+2*Y);
      vec4 dc = lim(c-w1, e1-c), dw = lim(w1-w2, c-w1), de = lim(e1-c, e2-e1); vec4 fe = flux(c+.5*dc, e1-.5*de), fw = flux(w1+.5*dw, c-.5*dc);
      #define SW(v) (v).xzyw
      dc = lim(c-s1, n1-c); dw = lim(s1-s2, c-s1); de = lim(n1-c, n2-n1); vec4 fn = SW(flux(SW(c+.5*dc), SW(n1-.5*de))), fs = SW(flux(SW(s1+.5*dw), SW(c-.5*dc)));
      vec4 q = vec4(c.x, c.x*c.yzw) - uDt/uDx*(fe - fw + fn - fs); q.x = max(q.x, .002);
      vec2 v = q.yz/q.x; float sp = length(v - uFl*step(1e-4, dot(uFl,uFl))); v = uFl + (v-uFl)/(1. + uFr*sp/q.x*uDt); float fo = q.w/q.x;
      float div = (e1.y-w1.y+n1.z-s1.z)/(2.*uDx), cu = (e1.z-w1.z-n1.y+s1.y)/(2.*uDx); vec2 gh = vec2(e1.x-w1.x, n1.x-s1.x)/(2.*uDx); float gen = smoothstep(3.5, 13., -div) + .6*smoothstep(8., 26., abs(cu)) + .6*smoothstep(.30, .75, length(gh)); fo += (1.-min(fo,1.))*min(1., gen*7.*uDt); fo *= exp(-uDt/uTau*(1.+1.4*smoothstep(.5,.1,fo))); { float lp = e1.x+w1.x+n1.x+s1.x-4.*c.x; q.x += clamp(lp*uNu*uDt/(uDx*uDx), -.2*q.x, .2*q.x); }
      { float av = .25*(e1.x+w1.x+n1.x+s1.x); float hm = min(av*1.5 + .04, 1.1); if (q.x > hm) { q.yz *= hm/q.x; q.x = hm; } } // one lonely column is never water
      vec2 w = uC + ((vec2(p)+.5)/float(uN) - .5)*uDx*float(uN);
      for (int i = 0; i < uNB; i++) { vec4 b = uB[i]; vec2 d = w - b.xy; float r = length(d); if (r > b.z*1.3) continue; float m = smoothstep(b.z*1.15, b.z*.75, r); v = mix(v, uB2[i].xy, 1.-exp(-uB[i].w*m*uDt)); fo += m*uB2[i].z*uDt; }
      for (int i = 0; i < uNS; i++) { vec4 b = uS[i]; float r = length(w-b.xy)/b.z; if (r > 2.2) continue; float g = exp(-r*r*2.)*2./(3.14159*b.z*b.z)*b.w*uDt; if (b.w < 0.) g = max(g, -.6*(q.x-.02)); float nh = max(q.x + g, .004); v = (v*q.x + max(g,0.)*uS2[i].xy)/(q.x + max(g,0.)); q.x = nh; fo += exp(-r*r*2.)*uS2[i].z*uDt; }
      // the edge of the window lets waves out
      vec2 ed = min(vec2(p), vec2(uN-1)-vec2(p)); float k = smoothstep(28., 0., min(ed.x, ed.y)); k = k*k*.25; q.x = mix(q.x, uD, k); v = mix(v, uFl, k); fo *= 1.-k; float mx = min(16., .50*uDx/uDt - 1.4); float V = length(v); if (V > mx) v *= mx/V; fo = clamp(fo, 0., 1.6);
      vec4 n = vec4(q.x, q.x*v, q.x*fo); if (!(n.x < 1e3)) n = vec4(uD, uD*uFl, 0.); o = uMix > 0. ? mix(texelFetch(tO, p, 0), n, uMix) : n; }`, C);
  const out = mat('uniform sampler2D tS; uniform float uD; void main(){ vec4 s = texelFetch(tS, ivec2(gl_FragCoord.xy), 0); float h = max(s.x, .002); o = vec4(h - uD, s.w/h, s.yz/h); }', { tS: U(null), uD: U(.18) });
  let N = 0, S = null, O = null; const F = { type: THREE.FloatType, format: THREE.RGBAFormat, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthBuffer: false, generateMipmaps: false };
  const alloc = (n) => { if (n === N) return; [...(S || []), ...(O || [])].forEach(r => r.dispose()); N = n; S = [0, 1, 2].map(() => new THREE.WebGLRenderTarget(n, n, F)); O = [0, 1].map(() => new THREE.WebGLRenderTarget(n, n, { ...F, type: THREE.HalfFloatType, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: true, anisotropy: 8 })); };
  const cur = { key: null, k: -1, a: 0, oa: 0, spec: null }, cb = new Float32Array(1);
  function fill(sp, t) { const B = sp.bodies ? sp.bodies(t) : [], Q = sp.sources ? sp.sources(t) : [], hw = sp.L / 2 + 2, near = (b) => Math.abs(b[0] - sp.c[0]) < hw && Math.abs(b[1] - sp.c[1]) < hw; let n = 0; for (const b of B) if (n < NB && near(b)) { C.uB.value[n].set(b[0], b[1], b[2], b[5] ?? 60); C.uB2.value[n++].set(b[3], b[4], b[6] ?? 0, 0); } C.uNB.value = n; n = 0; for (const b of Q) if (n < NB && near(b)) { C.uS.value[n].set(b[0], b[1], b[2], b[3]); C.uS2.value[n++].set(b[4] || 0, b[5] || 0, b[6] || 0, 0); } C.uNS.value = n; }
  // one half-frame (1/48 s) forward
  function advance() { const sp = cur.spec, n = sp.sub ?? 8, dt = HALF / n; C.uDt.value = dt; for (let i = 0; i < n; i++) { const t = cur.t0 + cur.k * HALF + (i + .5) * dt; fill(sp, t); C.uMix.value = 0; C.tS.value = S[0].texture; go(step, S[1]); C.tS.value = S[1].texture; C.tO.value = S[0].texture; C.uMix.value = .5; go(step, S[2]); const a = S[0]; S[0] = S[2]; S[2] = a; } cur.k++; }
  const emit = (i) => { out.uniforms.tS.value = S[0].texture; out.uniforms.uD.value = cur.spec.D ?? .18; go(out, O[i]); };
  // bring the water to film time t (start of the shutter); the pair O holds t and t + 1/48
  function to(key, spec, t) { const ac = R.autoClear; R.autoClear = false; alloc(spec.N || 1024); const t0 = spec.a - (spec.pre ?? 0), k = Math.max(0, Math.round((t - t0) / HALF)); C.uN.value = N; C.uDx.value = spec.L / N; C.uD.value = spec.D ?? .18; C.uFl.value.fromArray(spec.flow || [0, 0]); C.uFr.value = spec.fric ?? .012; C.uTau.value = spec.tau ?? 1.5; C.uNu.value = spec.nu ?? .02; C.uC.value.fromArray(spec.c);
    if (cur.key !== key || cur.k > k + 1 || cur.lastK > k) { cur.key = key; cur.spec = spec; cur.t0 = t0; cur.k = 0; cur.lastK = -1; init.uniforms.uD.value = spec.D ?? .18; init.uniforms.uFl.value.fromArray(spec.flow || [0, 0]); go(init, S[0]); }
    if (cur.lastK !== k) { let g = 0; while (cur.k < k) { advance(); if (++g % 60 === 0) { R.setRenderTarget(S[0]); R.getContext().readPixels(0, 0, 1, 1, R.getContext().RGBA, R.getContext().FLOAT, new Float32Array(4)); } } emit(0); advance(); emit(1); cur.lastK = k; } cur.at = t0 + k * HALF; R.autoClear = ac; R.setRenderTarget(null); }
  return { to, tex: () => O ? [O[0].texture, O[1].texture] : null, cur, info: () => ({ c: cur.spec?.c, L: cur.spec?.L }) };
}
