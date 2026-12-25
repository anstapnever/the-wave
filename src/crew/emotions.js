// A face is a handful of numbers, so any two faces blend. Angles in degrees, sizes relative to the rest face.
// ew eh = eye width/height, lu ll = upper/lower lid 0..1, arc = curve of the closed line (+ smile, - sleep), lt = tilt of the lid (+ angry), ex ey = eye offset (own look), iris = size of the warm glow
// by ba bc = brow height, angle (+ angry, - worried), curve; bl br = extra height of the left/right brow; bi = brows closer
// mw = half width, ms = smile, mk = crooked, mu ml = open up/down, mx my = offset, te = teeth, to = tongue, th = line thickness
// blush, puff (cheeks), flush (whole face red), sweat 0..1, sag/lift/pt = body: fatter bottom, breath, head pitch
export const NEUTRAL = { ew: 1, eh: 1, lu: 0, ll: 0, arc: -.15, lt: 0, ex: 0, ey: 0, lx: 0, ly: 0, iris: 1, by: 0, ba: -4, bc: .35, bl: 0, br: 0, bi: 0, mw: .062, ms: .022, mk: 0, mu: 0, ml: 0, mx: 0, my: 0, te: 0, to: 0, th: .0085, blush: .55, puff: 0, flush: 0, sweat: 0, sag: 0, lift: 0, pt: 0 };
const E = (o) => ({ ...NEUTRAL, ...o });
export const EMO = {
  neutral: E({}),
  happy: E({ eh: 1.03, ll: .44, arc: .35, by: .022, ba: -6, bc: .6, mw: .100, ms: .024, ml: .070, to: 1, blush: 1, puff: .22 }),
  joy: E({ lu: 1, ll: 1, arc: .62, by: .030, ba: -8, bc: .75, mw: .112, ms: .026, ml: .084, to: 1, blush: 1.1, puff: .28 }),
  proud: E({ lu: 1, ll: 1, arc: -.42, by: .040, ba: -9, bc: .6, mw: .098, ms: .044, mk: .008, blush: .95, puff: .34, lift: .5, pt: -7 }),
  shocked: E({ ew: 1.12, eh: 1.20, iris: .62, by: .062, ba: -13, bc: .8, mw: .046, ms: 0, mu: .040, ml: .056, my: -.014, blush: .25, sag: -.03 }),
  panic: E({ ew: 1.13, eh: 1.13, iris: .5, by: .055, ba: -24, bc: .15, mw: .118, ms: -.020, mu: .038, ml: .042, te: 1, my: -.004, blush: .25, sweat: 1, sag: -.04 }),
  determined: E({ eh: .97, lu: .36, ll: .16, lt: .36, by: -.030, ba: 20, bc: .15, bi: .018, mw: .070, ms: -.010, mk: .010, th: .0095, blush: .5, sag: .02 }),
  strain: E({ lu: .84, ll: .72, lt: .30, arc: .10, by: -.045, ba: 24, bc: -.1, bi: .028, mw: .092, ms: -.012, mu: .025, ml: .025, te: 1, blush: 1.1, flush: .5, puff: .4, sweat: .8, sag: .05 }),
  curious: E({ ew: 1.05, eh: 1.07, by: .020, ba: -5, bc: .5, bl: .040, br: -.012, mw: .036, ms: .010, mu: .010, ml: .014, mx: .014, blush: .6 }),
  guilty: E({ eh: .94, lu: .20, lt: -.30, ex: .012, ey: -.006, lx: .95, ly: -.45, by: .020, ba: -26, bc: .1, mw: .070, ms: -.012, mk: .020, mx: .022, blush: 1.15, sweat: .25, sag: .05, pt: 6 }),
  relief: E({ lu: 1, ll: 1, arc: -.5, by: .010, ba: -16, bc: .3, mw: .052, ms: .012, mu: .012, ml: .034, blush: .85, sag: .05, pt: -3 }),
  puffed: E({ ew: 1.05, eh: 1.05, iris: .8, by: .045, ba: -8, bc: .6, mw: .022, ms: .003, mu: .004, ml: .005, my: .010, th: .010, blush: .8, puff: 2.0, flush: .22 }),
  amazed: E({ ew: 1.12, eh: 1.15, iris: 1.35, by: .065, ba: -8, bc: .85, mw: .078, ms: .016, mu: .012, ml: .070, to: 1, blush: 1, puff: .12 }),
  sleepy: E({ eh: .97, lu: .66, ll: .10, arc: -.4, lt: -.10, by: -.004, ba: -8, bc: .2, mw: .034, ms: .004, mu: .005, ml: .012, blush: .65, sag: .05, pt: 5 }),
  sad: E({ eh: .98, lu: .16, lt: -.30, by: .018, ba: -28, bc: .05, mw: .062, ms: -.026, blush: .7, sag: .05, pt: 5 }),
};
EMO.blink = E({ lu: 1, ll: 1, arc: -.35 });
const K = Object.keys(NEUTRAL);
// {emotion, mix, k} or {emotions: {happy: .3, shocked: .7}}, then face: {any number above} wins
export function faceOf(s, out) { const a = EMO[s.emotion || 'neutral'] || NEUTRAL, b = s.mix ? EMO[s.mix] : null, k = s.k ?? 0; if (s.emotions) { let w = 0; for (const q of K) out[q] = 0; for (const e in s.emotions) { const v = s.emotions[e]; w += v; for (const q of K) out[q] += EMO[e][q] * v; } if (w < 1) for (const q of K) out[q] += NEUTRAL[q] * (1 - w); else for (const q of K) out[q] /= w; } else for (const q of K) out[q] = b ? a[q] + (b[q] - a[q]) * k : a[q]; if (s.face) Object.assign(out, s.face);
  if (s.blink) { const c = Math.min(1, Math.max(0, s.blink)); out.lu += (1 - out.lu) * c; out.ll += (1 - out.ll) * c * .98; out.by -= .010 * c; out.lt *= 1 - c; } return out; }
