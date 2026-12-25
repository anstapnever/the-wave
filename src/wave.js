// The mountain of water: one solitary wave travelling along +z. The same formulas in JS (ship, camera, spray) and GLSL (surface).
export const G = `
uniform float uZc, uH, uS0, uS1, uP, uJag, uBo;
// the torn white step that runs in front of the wave: metres behind its edge
float wIn(float x, float s){ float q = sqrt(s*s + 676.) - 26.; return s > 0. ? uS0 - q - 3.2 - 1.5*sin(x/9.3 + .6) - .9*sin(x/4.1 + 1.) - .5*sin(x/1.7 + 2.) : 0.; }
float wBore(float x, float s){ if (uBo <= 0.) return 0.; float e = wIn(x, s); return e <= 0. ? 0. : uBo*(1. - exp(-e/.9))*exp(-e/46.)*(1. + .22*sin(x/3.3 + e*.5) + .16*sin(x/1.31 - e*.9 + 1.)); }
float wCrest(float x){ return uZc + 70.*sin(x/760. + .4) + 26.*sin(x/283. + 2.1) + 9.*sin(x/97. + .7); }
float wTop(float x){ float a = .085*sin(x/930. + 5.1) + .050*sin(x/410. + 1.2) + .022*sin(x/173. + 3.3) + .009*sin(x/71. + .9); float b = .15*sin(x/2450. + 1.9) + .20*(1.-abs(sin(x/930. + .8 + .5*sin(x/510.)))) + .11*(1.-abs(sin(x/391. + 2.7 + .6*sin(x/230.)))) + .055*(1.-abs(sin(x/148. + .3))) + .022*(1.-abs(sin(x/53. + 1.1))) - .16; return uH*(1. + mix(a, b, uJag)); }
float wProf(float s){ float r = 26., q = sqrt(s*s + r*r) - r; return s > 0. ? pow(max(0., 1. - q/uS0), uP) : pow(max(0., 1. - q/uS1), 1.75); }
float wH(vec2 xz){ if (uH < .5) return 0.; float s = xz.y - wCrest(xz.x), p = wProf(s); if (p <= 0.) return 0.; float h = p*wTop(xz.x); float e = p*(1.-p)*4.; h += e*(11.*sin(xz.x/61. + 1.7*sin(s/210.)) + 6.*sin(xz.x/27. + 2.3*sin(s/130. + 1.))) ; return h + wBore(xz.x, s); }
`;
const S = Math.sin;
export const crest = (x, w) => w.zc + 70 * S(x / 760 + .4) + 26 * S(x / 283 + 2.1) + 9 * S(x / 97 + .7);
export const top = (x, w) => { const a = .085 * S(x / 930 + 5.1) + .050 * S(x / 410 + 1.2) + .022 * S(x / 173 + 3.3) + .009 * S(x / 71 + .9), A = Math.abs, b = .15 * S(x / 2450 + 1.9) + .20 * (1 - A(S(x / 930 + .8 + .5 * S(x / 510)))) + .11 * (1 - A(S(x / 391 + 2.7 + .6 * S(x / 230)))) + .055 * (1 - A(S(x / 148 + .3))) + .022 * (1 - A(S(x / 53 + 1.1))) - .16; return w.H * (1 + a + (b - a) * w.jag); };
export const prof = (s, w) => { const r = 26, q = Math.sqrt(s * s + r * r) - r; return s > 0 ? Math.max(0, 1 - q / w.S0) ** w.P : Math.max(0, 1 - q / w.S1) ** 1.75; };
export const inWave = (x, s, w) => s > 0 ? w.S0 - (Math.sqrt(s * s + 676) - 26) - 3.2 - 1.5 * S(x / 9.3 + .6) - .9 * S(x / 4.1 + 1) - .5 * S(x / 1.7 + 2) : 0;
export const bore = (x, s, w) => { if (!w.bo) return 0; const e = inWave(x, s, w); return e <= 0 ? 0 : w.bo * (1 - Math.exp(-e / .9)) * Math.exp(-e / 46) * (1 + .22 * S(x / 3.3 + e * .5) + .16 * S(x / 1.31 - e * .9 + 1)); };
export function height(x, z, w) { if (!w || w.H < .5) return 0; const s = z - crest(x, w), p = prof(s, w); if (p <= 0) return 0; const e = p * (1 - p) * 4; return p * top(x, w) + e * (11 * S(x / 61 + 1.7 * S(s / 210)) + 6 * S(x / 27 + 2.3 * S(s / 130 + 1))) + bore(x, s, w); }
export function normal(x, z, w, e = 2) { const a = (height(x - e, z, w) - height(x + e, z, w)) / (2 * e), b = (height(x, z - e, w) - height(x, z + e, w)) / (2 * e), l = Math.hypot(a, 1, b); return [a / l, 1 / l, b / l]; }
export const WAVE0 = { zc: -20000, H: 0, S0: 950, S1: 2600, P: 2.0, jag: 0, bo: 0 };
// arc length along the slope: the pattern of the water stays with the water, the wave runs through it and pulls it up its face
export function arcTable(w, n = 2048) { const a = new Float32Array(n * 4), lo = -w.S1, hi = w.S0, ds = (hi - lo) / (n - 1); let acc = hi; a[(n - 1) * 4] = hi; let hp = 0; for (let i = n - 2; i >= 0; i--) { const h = w.H * prof(lo + i * ds, w); acc -= Math.hypot(ds, h - hp); hp = h; a[i * 4] = acc; } return a; }
