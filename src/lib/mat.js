// Procedural surfaces. surf({ color, rough, metal, glsl, ... }) = a physical material whose look is written in GLSL. No image files anywhere.
//   in:  vec3 p   position in the object's own space (for InstancedMesh: instance scale applied, plus a per-instance offset so copies differ)
//        vec3 n   normal in that space,  float sd  random 0..1 per instance / per object
//   out: vec3 col (linear albedo, starts as `color`), float rgh, float mtl, float h (height in object units, becomes a normal), vec3 emi (emission)
//   noise: ns(vec3) 0..1, fbm(vec3) 0..1 (5 octaves), h11(float), h13(vec3), h33(vec3), vor(vec3) -> vec2(F1, F2-F1), tri(p,n) dominant-plane uv, ridg(vec3)
import * as THREE from 'three'; import { scan as SC, SCAN } from './scan.js';
export const GLSL = `
float h11(float p){ p = fract(p*.1031); p *= p+33.33; p *= p+p; return fract(p); }
float h13(vec3 p){ p = fract(p*.1031); p += dot(p, p.zyx+31.32); return fract((p.x+p.y)*p.z); }
vec3 h33(vec3 p){ p = fract(p*vec3(.1031,.1030,.0973)); p += dot(p, p.yxz+33.33); return fract((p.xxy+p.yxx)*p.zyx); }
float ns(vec3 x){ vec3 i = floor(x), f = fract(x); f = f*f*f*(f*(f*6.-15.)+10.); return mix(mix(mix(h13(i),h13(i+vec3(1,0,0)),f.x),mix(h13(i+vec3(0,1,0)),h13(i+vec3(1,1,0)),f.x),f.y),mix(mix(h13(i+vec3(0,0,1)),h13(i+vec3(1,0,1)),f.x),mix(h13(i+vec3(0,1,1)),h13(i+vec3(1,1,1)),f.x),f.y),f.z); }
const mat3 NR = mat3(0.,.8,.6,-.8,.36,-.48,-.6,-.48,.64);
float fbm(vec3 p){ float s = 0., a = .5; for (int i=0;i<5;i++){ s += a*ns(p); p = NR*p*2.03+7.1; a *= .5; } return s/.97; }
float ridg(vec3 p){ float s = 0., a = .5; for (int i=0;i<4;i++){ s += a*(1.-abs(ns(p)*2.-1.)); p = NR*p*2.07+3.7; a *= .5; } return s/.94; }
vec2 vor(vec3 x){ vec3 i = floor(x), f = fract(x); float a = 9., b = 9.; for (int z=-1;z<=1;z++) for (int y=-1;y<=1;y++) for (int w=-1;w<=1;w++){ vec3 g = vec3(w,y,z); float d = length(g + h33(i+g) - f); if (d<a){ b = a; a = d; } else if (d<b) b = d; } return vec2(a, b-a); }
vec2 tri(vec3 p, vec3 n){ n = abs(n); return n.y > n.x && n.y > n.z ? p.xz : n.x > n.z ? p.zy : p.xy; }
`;
let uid = 0;
export function surf({ color = 0x888888, rough = .7, metal = 0, glsl = '', bump = 1, uniforms = {}, side = THREE.FrontSide, scan = null, ...rest } = {}) {
  // scan: { id, tile (metres), col, rgh, g: strengths 0..1 } or a list = a photographed surface multiplied over the drawn one
  const sl = (scan && !/noscan/.test(globalThis.location?.search || '') ? [].concat(scan) : []); if (sl.length) { uniforms = { ...uniforms }; sl.forEach((c, i) => { uniforms['uScan' + i] = SC(c.id); glsl += `\n { vec3 gg; vec2 sv = scn(uScan${i}, p${c.off ? ' + ' + c.off.toFixed(2) : ''}, n, ${c.tile.toFixed(4)}, gg); float sm = ${c.mask || '1.'}; col *= mix(1., sv.x, sm*${(c.col ?? .5).toFixed(3)}); rgh = clamp(rgh*mix(1., sv.y, sm*${(c.rgh ?? .5).toFixed(3)}), .05, 1.); sG += gg*sm*${(c.g ?? .6).toFixed(3)}; }`; }); }
  const m = new THREE.MeshPhysicalMaterial({ color, roughness: rough, metalness: metal, side, ...rest }); const id = glsl ? 'surfg' + (uid++) : 'surf0';
  m.onBeforeCompile = (s) => { Object.assign(s.uniforms, uniforms); const ud = Object.entries(uniforms).map(([k, u]) => `uniform ${typeof u.value === 'number' ? 'float' : u.value.isVector2 ? 'vec2' : u.value.isVector3 || u.value.isColor ? 'vec3' : u.value.isVector4 ? 'vec4' : 'sampler2D'} ${k};`).join('\n');
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vSP, vSN; varying float vSd;').replace('#include <begin_vertex>', `#include <begin_vertex>
      { vec3 sc = vec3(1.); float sd = 0.; vec3 tr = modelMatrix[3].xyz;
      #ifdef USE_INSTANCING
        sc = vec3(length(instanceMatrix[0].xyz), length(instanceMatrix[1].xyz), length(instanceMatrix[2].xyz));
      #endif
      #ifdef USE_INSTANCING_COLOR
        sd = fract(instanceColor.r*91.7 + instanceColor.g*47.3 + instanceColor.b*13.1);
      #endif
      sd = fract(sd + float(gl_InstanceID)*.61803); vSd = sd; vSP = position*sc + sd*37.; vSN = normal; }`);
    s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>\nvarying vec3 vSP, vSN; varying float vSd;\n${ud}\n${GLSL}\n${sl.length ? SCAN : ''}\nvec3 sG; vec3 sEmi; float sRgh, sMtl, sH;`)
      .replace('#include <color_fragment>', `#include <color_fragment>\n { vec3 p = vSP, n = normalize(vSN); float sd = vSd; vec3 col = diffuseColor.rgb, emi = vec3(0.); float rgh = roughness, mtl = metalness, h = 0.; sG = vec3(0.); ${glsl}\n diffuseColor.rgb = max(col, 0.); sEmi = emi; sRgh = clamp(rgh, .04, 1.); sMtl = clamp(mtl, 0., 1.); sH = h; }`)
      .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = sRgh;').replace('#include <metalnessmap_fragment>', 'float metalnessFactor = sMtl;')
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>\n ${bump ? `{ vec3 sx = dFdx(vViewPosition), sy = dFdy(vViewPosition); vec3 N = normal; vec2 dh = vec2(dFdx(sH), dFdy(sH))*${bump.toFixed(3)}; dh += vec2(dot(sG, dFdx(vSP)), dot(sG, dFdy(vSP))); vec3 r1 = cross(sy, N), r2 = cross(N, sx); float dt = dot(sx, r1); vec3 g = sign(dt)*(dh.x*r1 + dh.y*r2); normal = normalize(max(abs(dt), 1e-9)*N - g); }` : ''}`)
      .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\n totalEmissiveRadiance += sEmi;'); };
  m.customProgramCacheKey = () => id; return m;
}
// ready-made looks: colour is the only thing most callers change
export const paintedWood = (color, o = {}) => surf({ color, rough: .55, ...o, glsl: `vec2 q = tri(p, n); float g = fbm(vec3(q.x*9., q.y*.7, 3.)); float ch = smoothstep(.62,.70, fbm(p*2.3+5.) + .25*(fbm(p*9.)-.5)); vec3 wd = mix(vec3(.22,.12,.06), vec3(.42,.26,.14), g); col *= .82+.3*fbm(p*1.7); col = mix(col, wd, ch*${(o.wear ?? .8).toFixed(2)}); rgh = mix(.42+.25*g, .85, ch); h = g*.012 - ch*.02;` });
export const wood = (color = 0x6b4226, o = {}) => surf({ color, rough: .5, ...o, glsl: `vec2 q = tri(p, n); float w = fbm(vec3(q*vec2(.35,.05)*${(o.scale ?? 1).toFixed(2)}, 1.)); float r = sin((q.x*1.6*${(o.scale ?? 1).toFixed(2)} + w*9.)*6.); float g = fbm(vec3(q.x*14., q.y*.5, 2.)*${(o.scale ?? 1).toFixed(2)}); col *= .62 + .35*smoothstep(-1.,1.,r) + .45*g; rgh = .38+.35*g; h = -.01*g - .006*r;` });
export const plaster = (color, o = {}) => surf({ color, rough: .92, ...o, glsl: `float a = fbm(p*.9), b = fbm(p*5.); float st = fbm(vec3(p.x*2.2, p.y*.25, p.z*2.2)); col *= .80+.28*a+.10*b; col = mix(col, col*vec3(.62,.55,.47), smoothstep(.52,.85,st)*.55); float ck = smoothstep(.035,.0, vor(p*.55+a).y)*smoothstep(.5,.75,a); col *= 1.-.5*ck; h = b*.03 + a*.05 - ck*.05;` });
export const brass = (o = {}) => surf({ color: 0xc8923a, rough: .28, metal: 1, ...o, glsl: `float a = fbm(p*2.), sc = fbm(vec3(p.x*30., p.y*2., p.z*30.)); float pat = smoothstep(.55,.8,a); col = mix(col, vec3(.20,.13,.06), pat*.6); rgh = .20+.35*a+.12*sc; h = sc*.002;` });
export const iron = (color = 0x2b2d31, o = {}) => surf({ color, rough: .5, metal: .8, ...o, glsl: `float a = fbm(p*2.5), r = smoothstep(.56,.72, fbm(p*1.6+9.)); col = mix(col*(.8+.4*a), vec3(.32,.13,.05)*(.6+.8*a), r*.75); mtl *= 1.-r; rgh = mix(.4+.2*a, .95, r); h = a*.006 + r*.01;` });
export const stone = (color = 0x9b9080, o = {}) => surf({ color, rough: .93, ...o, glsl: `float a = fbm(p*1.3), b = fbm(p*7.); vec2 v = vor(p*1.1); col *= .68+.42*a+.18*b; col = mix(col, vec3(.16,.19,.08), smoothstep(.62,.8,fbm(p*.8+3.))*.45); h = a*.10 + b*.03 - smoothstep(.06,0.,v.y)*.05;` });
export const cloth = (color, o = {}) => surf({ color, rough: .95, side: THREE.DoubleSide, sheen: .5, sheenRoughness: .6, sheenColor: new THREE.Color(color), ...o, glsl: `vec2 q = tri(p, n)*${(o.weave ?? 60).toFixed(1)}; float w = sin(q.x)*sin(q.y); col *= .88+.12*w+.16*(fbm(p*3.)-.5); h = w*.002;` });
export const glass = (o = {}) => new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: .04, metalness: 0, transparent: true, opacity: .16, envMapIntensity: 1.6, clearcoat: 1, clearcoatRoughness: .02, side: THREE.DoubleSide, depthWrite: false, ...o });
export const glow = (color, k = 4) => new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(k) });
