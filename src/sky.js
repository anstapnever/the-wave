// The sky: three layers of cloud over a milky horizon, baked once per look into a wide picture (azimuth x elevation). Everything reflects and scatters this one picture.
import * as THREE from 'three';
export const NOISE = `float h12(vec2 p){ vec3 q = fract(vec3(p.xyx)*.1031); q += dot(q, q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float n2(vec2 x){ vec2 i = floor(x), f = fract(x); f = f*f*f*(f*(f*6.-15.)+10.); return mix(mix(h12(i),h12(i+vec2(1,0)),f.x),mix(h12(i+vec2(0,1)),h12(i+vec2(1,1)),f.x),f.y); }
const mat2 RT = mat2(.80,.60,-.60,.80); float fb(vec2 p, int o){ float s = 0., a = .5, w = 0.; for (int i=0;i<9;i++){ if (i>=o) break; s += a*n2(p); w += a; p = RT*p*2.03 + 17.3; a *= .53; } return s/w; }`;
// elevation axis: v = 0..1 -> -3 .. 90 deg, denser near the horizon
export const SKYUV = `vec2 skyUV(vec3 d){ float e = asin(clamp(d.y, -1., 1.)); float v = e < 0. ? e*1. : e; v = clamp((v + .05)/1.6208, 0., 1.); return vec2(atan(d.x, -d.z)/6.2831853 + .5, sqrt(v)); }
vec3 sky(sampler2D t, vec3 d, float lod){ vec2 u = skyUV(d); return textureLod(t, u, lod).rgb; }`;
export function createSky(R) {
  const W = 8192, H = 2048, U = (v) => ({ value: v }), cache = new Map();
  const m = new THREE.ShaderMaterial({ depthTest: false, depthWrite: false, vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }', uniforms: { uSun: U(new THREE.Vector3()), uCov: U(.5), uWarm: U(1), uSeed: U(0), uJ: U(new THREE.Vector2()), uGl: U(1), uDk: U(1) }, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, transparent: true,
    fragmentShader: `precision highp float; varying vec2 vUv; uniform vec3 uSun; uniform float uCov, uWarm, uSeed, uGl, uDk; uniform vec2 uJ; ${NOISE}
    vec2 warp(vec2 p){ return p + 1.1*vec2(fb(p*.7+3.1, 4), fb(p*.7+9.7, 4)) - .55; }
    float dA(vec2 p){ vec2 q = warp(p); float a = fb(q*vec2(1.,1.35), 8); float b = fb(q*3.1 + 5., 5); return smoothstep(.66 - .36*uCov, .86 - .24*uCov, a + .20*(b-.5)); }   // broken stratocumulus
    float dB(vec2 p){ vec2 q = warp(p*.6 + 31.); float a = fb(q*vec2(.55,1.9), 7); return smoothstep(.40, .82, a); }   // high streaks
    void main(){ vec2 uv = vUv + uJ; float az = (uv.x-.5)*6.2831853, e = uv.y*uv.y*1.6208 - .05; vec3 d = vec3(sin(az)*cos(e), sin(e), -cos(az)*cos(e)); float y = max(d.y, .004);
      float c = max(0., dot(d, uSun)); vec2 sd = normalize(uSun.xz); float hz = exp(-max(d.y, 0.)*9.);
      vec3 zen = vec3(.30,.36,.43), hor = mix(vec3(.66,.66,.64), vec3(.92,.76,.61), uWarm); vec3 col = mix(zen, hor, exp(-y*3.4)); vec3 sunc = vec3(1.,.86,.66);
      col += sunc*(pow(c, 5.)*.55 + pow(c, 40.)*1.3)*uGl;
      { vec2 p = d.xz/y*.55 + uSeed*3.; float o = dB(p), l = dB(p + sd*.12); vec3 k = vec3(.70,.69,.69) + sunc*(.28 + .75*pow(c, 4.)*uGl)*exp(-l*1.2); col = mix(col, k, o*.62*smoothstep(.02,.14,d.y)); }
      { vec2 p = d.xz/(y+.06)*.62 + uSeed; float o = dA(p); float s = 0., st = .045; for (int i=1;i<=6;i++){ s += dA(p + sd*st*float(i))*(1. + .25*float(i)); } float T = exp(-s*.34), ed = o*(1.-o)*4.;
        vec3 sh = mix(vec3(.235,.255,.28), vec3(.44,.41,.39), exp(-y*5.))*uDk, lt = vec3(1.06,.93,.80)*(.62 + 1.25*pow(c, 3.)*uGl); vec3 k = mix(sh, lt, T*.85) + sunc*ed*pow(c, 6.)*1.5*uGl; k *= .86 + .28*fb(p*9., 4); col = mix(col, k, o*mix(.45, .96, smoothstep(.01,.16,d.y))); }
      // the last degrees over the horizon drown in milk
      vec3 milk = mix(vec3(.55,.57,.57), vec3(.90,.75,.60), uWarm*(.45+.55*pow(.5+.5*dot(normalize(vec2(d.x,d.z)), sd), 2.)))*(.92 + .8*pow(c, 6.)*uGl); col = mix(col, milk, clamp(pow(hz, 2.6)*.92, 0., 1.)); if (d.y < 0.) col = milk; gl_FragColor = vec4(col/8., .125); }` });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), m); quad.frustumCulled = false; const qc = new THREE.Camera();
  return { get(o) { const k = JSON.stringify(o); if (cache.has(k)) return cache.get(k); const rt = new THREE.WebGLRenderTarget(W, H, { type: THREE.HalfFloatType, depthBuffer: false, generateMipmaps: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, wrapS: THREE.RepeatWrapping }); const u = m.uniforms; u.uSun.value.fromArray(o.sun).normalize(); u.uCov.value = o.cov ?? .5; u.uWarm.value = o.warm ?? 1; u.uSeed.value = o.seed ?? 0; u.uGl.value = o.glow ?? 1; u.uDk.value = o.dark ?? 1;
      const ac = R.autoClear; R.autoClear = false; R.setRenderTarget(rt); R.setClearColor(0, 0); R.clear(); for (let i = 0; i < 8; i++) { u.uJ.value.set(((i * .618) % 1 - .5) / W, ((i + .5) / 8 - .5) / H); if (i === 7) { rt.texture.generateMipmaps = true; rt.texture.minFilter = THREE.LinearMipmapLinearFilter; } R.setRenderTarget(rt); R.render(quad, qc); } R.setRenderTarget(null); R.autoClear = ac;
      const px = new Float32Array(4), hb = new Uint16Array(4); const at = (d) => { const e = Math.asin(d[1]), uu = Math.atan2(d[0], -d[2]) / 6.2831853 + .5, vv = Math.sqrt(Math.max(0, (e + .05) / 1.6208)); R.readRenderTargetPixels(rt, Math.min(W - 1, uu * W | 0), Math.min(H - 1, vv * H | 0), 1, 1, hb); return [0, 1, 2].map(i => THREE.DataUtils.fromHalfFloat(hb[i])); };
      // a small table for the sky light of the engine
      const T = []; for (let j = 0; j < 9; j++) { const r = []; for (let i = 0; i < 16; i++) { const a = (i + .5) / 16 * 6.2832, e = (j + .5) / 9 * 1.5708; r.push(at([Math.sin(a) * Math.cos(e), Math.sin(e), -Math.cos(a) * Math.cos(e)])); } T.push(r); }
      const s = { tex: rt.texture, sun: u.uSun.value.toArray(), light: (d) => { const e = Math.asin(Math.min(1, Math.max(0, d.y))), a = (Math.atan2(d.x, -d.z) + 6.28319) % 6.28319; return T[Math.min(8, e / 1.5708 * 9 | 0)][Math.min(15, a / 6.28319 * 16 | 0)]; } }; let sm = [0, 0, 0], w = 0; T.forEach((r, j) => r.forEach(c => { const q = Math.cos((j + .5) / 9 * 1.5708); c.forEach((v, i) => sm[i] += v * q); w += q; })); s.avg = sm.map(v => v / w); cache.set(k, s); return s; } };
}
