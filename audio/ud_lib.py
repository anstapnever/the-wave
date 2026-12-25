"""Sound effects and ambience for the film. Every generator returns a mono or stereo array, peak about 1.
water = clouds of Minnaert bubbles (f = 3.26 / r, van den Doel damping) + turbulent noise; wood, clay, brass = damped modes hit or rubbed (stick-slip)"""
import math
import numpy as np
from numba import njit
from scipy.signal import fftconvolve
from synth import SR, tv, seed, bp, lp, hp, pts, sstep, fade, nrm, pan2, slow, modal, db, sosfilt, butter

# ------------------------------------------------------------------ water
@njit(cache=True, fastmath=True, nogil=True)
def _bub(n, t0, rad, amp, xi, pan):
    y = np.zeros((n, 2))
    for k in range(len(t0)):
        r = rad[k]; f = 3.26 / r; d = .13 / r + .0072 * r ** -1.5
        if f > 15000: continue
        i0 = int(t0[k] * 48000); m = min(n - i0, int(48000 * 6.5 / d)); ph = 0.; at = 48000 * .35 / f
        gl = amp[k] * math.cos((pan[k] + 1) * math.pi / 4); gr = amp[k] * math.sin((pan[k] + 1) * math.pi / 4)
        for i in range(m):
            t = i / 48000.; ph += 2 * math.pi * f * (1 + xi[k] * d * t) / 48000.; e = math.exp(-d * t) * (i / at if i < at else 1.); s = e * math.sin(ph)
            y[i0 + i, 0] += gl * s; y[i0 + i, 1] += gr * s
    return y
def bubbles(d, rate, rlo, rhi, r, skew=1.6, width=.6, xi=(.02, .22), pan=0., apow=1.2):
    """rate(t) bubbles per second (array over tv(d)), radii rlo..rhi metres, small ones more frequent"""
    t = tv(d); c = np.cumsum(np.broadcast_to(rate, t.shape)) / SR; N = r.poisson(c[-1]); at = np.interp(np.sort(r.uniform(0, c[-1], N)), c, t)
    rad = rlo * (rhi / rlo) ** (r.uniform(0, 1, N) ** skew); a = (rad / rhi) ** apow * r.uniform(.15, 1, N) ** 1.6
    return _bub(len(t), at, rad, a, r.uniform(*xi, N), np.clip(pan + r.normal(0, width, N), -1, 1))
def plop(r, size=1., pan=0.):
    """an object goes into water: slap, cavity, 'gloop', a few drops"""
    d = .75; t = tv(d); rad = .0075 * size; y = bp(r.standard_normal(len(t)), 500, 6000) * np.exp(-t / .006) * .10
    b = _bub(len(t), np.array([.004, .055 + .03 * size, .10 + .04 * size]), np.array([rad * .55, rad, rad * .62]), np.array([.35, 1., .4]), np.array([.05, .32, .3]), np.zeros(3))[:, 0]
    s = bubbles(d, 90 * np.exp(-np.abs(t - .12) / .09), .0008, .003, r, width=.3); return nrm(fade(pan2(y + b, pan) + s * .22, .0005, .1))
def splash(r, d=1.8, size=1., pan=0.):
    t = tv(d); n = len(t); slap = bp(r.standard_normal((n, 2)), 180, 5200) * (np.minimum(t / .003, 1) * np.exp(-t / .045))[:, None]
    body = lp(r.standard_normal((n, 2)), 260) * (np.minimum(t / .012, 1) * np.exp(-t / .13))[:, None] * 2.0
    spray = np.stack([hp(r.standard_normal(n) * np.maximum(0, slow(n, r, .006, 1)) ** 1.5, 2600, 1) for _ in (0, 1)], 1) * (np.minimum(t / .05, 1) * np.exp(-t / (.26 * size)))[:, None]
    big = bubbles(d, 150 * np.exp(-t / .22) * sstep(t, .02, .10), .004, .022 * size, r, 1.3); small = bubbles(d, 900 * np.exp(-t / .38) * sstep(t, .03, .16), .0006, .005, r, 1.4)
    return nrm(fade(slap * .55 + body * .6 + spray * .16 + big * .55 + small * .5, .0008, .3))
def crash(r, hits, d=5.2):
    """the whole sea lands. hits: (seconds from start, weight)"""
    t = tv(d); n = len(t); out = np.zeros((n, 2)); nz = r.standard_normal((n, 2)); c = r.standard_normal(n)[:, None]; low = lp(c * .8 + nz * .3, 75, 3); mid = bp(c * .4 + nz * .8, 90, 620); wave = bp(nz, 350, 3000, 1); hiss = hp(bp(r.standard_normal((n, 2)), 1800, 11000, 1), 1500)
    for h, w in hits:
        u = t - h; g = u >= 0; e = lambda a, k: np.where(g, np.minimum(np.maximum(u, 0) / a, 1) * np.exp(-np.maximum(u - a, 0) / k), 0) * w
        out += low * e(.018, .55)[:, None] * 6.5 + mid * e(.006, .30)[:, None] * 1.5 + wave * e(.004, .24)[:, None] * .62 + hiss * e(.05, .55)[:, None] * .26
        out += (np.sin(2 * np.pi * np.cumsum(np.where(g, 34 + 38 * np.exp(-np.maximum(u, 0) / .09), 0)) / SR) * e(.004, .28))[:, None] * .85
    h0 = hits[0][0]; long = sstep(t, h0, h0 + .35) * np.exp(-np.maximum(t - h0 - .3, 0) / 1.15); surge = 1 + .35 * slow(n, r, .3, 1)
    out += hiss * (long * surge)[:, None] * .20 + bp(r.standard_normal((n, 2)), 300, 1600, 1) * (long * surge)[:, None] * .15
    out += bubbles(d, 420 * long, .003, .03, r, 1.2) * .50 + bubbles(d, 2200 * long, .0006, .006, r, 1.3) * .42
    drops = np.where(t > h0 + .5, np.exp(-(t - h0 - .5) / .9), 0); out += bubbles(d, 70 * drops, .0009, .0035, r, 1., .8) * .30
    return nrm(fade(np.tanh(nrm(out) * 1.9), .001, .8))
def rushing(d, env, r, lo=200, hi=2600, rate=700, rhi=.012):
    """moving water inside a big hanging ball / the bulging sea"""
    t = tv(d); n = len(t); e = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(env)), env); g = np.maximum(.1, 1 + .4 * slow(n, r, .07, 1))
    y = bp(r.standard_normal((n, 2)), lo, hi, 1) * (e * g)[:, None] * .5 + bubbles(d, rate * e + .01, .0012, rhi, r, 1.3) * .9; return nrm(fade(y, .02, .06))
def drop(r, f=1900, v=1.):
    """one drop falls into still water and rings"""
    t = tv(1.1); ra = 3.26 / f; y = _bub(len(t), np.array([.0, .010, .118]), np.array([ra * .6, ra, ra * .8]), np.array([.25, 1., .28]), np.array([.05, .35, .3]), np.zeros(3))[:, 0]
    y += modal([f * 1.02, f * 1.51, f * 2.23], [.10, .05, .03], [.20, .14, .08], 1.1, r); y[:60] += r.standard_normal(60) * .08 * np.hanning(60); return fade(y, .0006, .2) * v

# ------------------------------------------------------------------ wood, rope, clay, cloth, brass
def creak(r, d=.9, f0=22, f1=46, modes=(210, 335, 540, 820, 1380), soft=1.):
    """rope / timber stick-slip: an uneven train of small slips rings a hollow wooden body"""
    n = int(d * SR + .5); x = np.zeros(n); u = np.linspace(0, 1, n); f = (f0 + (f1 - f0) * np.sin(np.pi * u ** .8)) * np.exp(slow(n, r, .07, .16)); ph = np.cumsum(f) / SR; k = np.flatnonzero(np.diff(np.floor(ph)) > 0); a = np.sin(np.pi * u[k]) ** .7 * r.uniform(.35, 1, len(k)); x[k] = a
    x = np.convolve(x, np.hanning(26))[:n] + .25 * np.convolve(x, r.standard_normal(260) * np.exp(-np.arange(260) / 60))[:n]
    h = modal(np.array(modes) * r.uniform(.95, 1.05, len(modes)), np.array([1, .9, .7, .5, .3])[:len(modes)], np.array([.022, .018, .013, .009, .006])[:len(modes)], .12, r); y = fftconvolve(x, h)[:n]
    y += .05 * bp(r.standard_normal(n), 500, 2600) * np.sin(np.pi * u) * np.abs(y / np.abs(y).max()) ** .5 * np.abs(y).max(); return nrm(fade(lp(y, 3200 * soft), .02, .08))
def tile(r, f=None, v=1.):
    """two pieces of fired clay touch"""
    f = f or r.uniform(1050, 1900); rat = np.array([1, 1.47, 2.09, 2.56, 3.39, 4.2]) * r.uniform(.98, 1.02, 6); y = modal(f * rat, np.array([.5, .42, .36, .25, .15, .09]) * r.uniform(.6, 1.2, 6), np.array([.030, .024, .018, .014, .009, .006]), .22, r)
    y[:140] += bp(r.standard_normal(140), 800, 7000) * np.exp(-np.arange(140) / 35) * .35; y += modal([330 * r.uniform(.9, 1.1)], [.22], [.018], .22); return fade(y, .0004, .04) * v * .7
def clatter(r, d, rate, v=1., f=(950, 2100), w=.6):
    t = tv(d); c = np.cumsum(np.broadcast_to(rate, t.shape)) / SR; N = r.poisson(c[-1]); out = np.zeros((len(t) + int(.25 * SR), 2))
    for a in np.interp(r.uniform(0, c[-1], N), c, t): y = tile(r, r.uniform(*f), r.uniform(.2, 1) ** 1.5); i = int(a * SR); out[i:i + len(y)] += pan2(y, r.uniform(-w, w))
    return nrm(fade(out, .001, .05), v)
def wood(r, f=240, v=1., d=.4, tau=1.):
    y = modal(f * np.array([1, 1.58, 2.42, 3.55, 5.1]) * r.uniform(.98, 1.02, 5), [.6, .4, .26, .13, .06], np.array([.055, .035, .022, .012, .007]) * tau, d, r); y[:300] += bp(r.standard_normal(300), 300, 3500) * np.exp(-np.arange(300) / 60) * .2; return fade(y, .0007, .05) * v * .75
def thud(r, f=95, tau=.05, v=1., soft=700):
    d = .35; t = tv(d); y = np.sin(2 * np.pi * (f * .72 * t + f * .28 * .02 * (1 - np.exp(-t / .02)) * 1.) ) * np.exp(-t / tau) * .8 + lp(r.standard_normal(len(t)), soft) * np.exp(-t / (tau * .35)) * .9; return fade(y, .0015, .08) * v * .8
def felt(r, v=1.):
    """a wool foot on something hard"""
    t = tv(.16); y = thud(r, r.uniform(120, 150), .024, .7, 520)[:len(t)]; y = y + bp(r.standard_normal(len(t)), 350, 2100) * np.minimum(t / .004, 1) * np.exp(-t / .020) * .28; return fade(y, .002, .04) * v
def flap(r, d=.16, lo=110, hi=1700, v=1., k=.12):
    t = tv(d); n = len(t); e = np.minimum(t / (d * k), 1) * np.exp(-np.maximum(t - d * k, 0) / (d * .22)); y = bp(r.standard_normal(n), lo, hi, 1) * e + .8 * lp(r.standard_normal(n), lo * 2) * e; return nrm(fade(y, .003, .03), v)
def flutter(r, d, rate, amp, lo=140, hi=2200, w=.5):
    """cloth in wind: rate Hz and amp are curves (arrays over 0..1)"""
    n = int(d * SR + .5); out = np.zeros((n + SR // 2, 2)); t = 0.
    while t < d:
        u = t / d; f = np.interp(u, np.linspace(0, 1, len(rate)), rate); a = np.interp(u, np.linspace(0, 1, len(amp)), amp); y = flap(r, min(.24, 1.5 / f), lo, hi * (.5 + a * .7), a * r.uniform(.4, 1)); i = int(t * SR); out[i:i + len(y)] += pan2(y, r.normal(0, w)); t += r.uniform(.65, 1.4) / f
    return fade(out[:n], .02, .06)
def whoosh(r, d, peak=.5, f=(300, 1500, 500), q=1.1, w=0., pw=2.):
    n = int(d * SR + .5); u = np.linspace(0, 1, n); e = np.where(u < peak, (u / peak) ** pw, ((1 - u) / (1 - peak)) ** (pw * .8)); c = np.interp(u, [0, peak, 1], f); nz = r.standard_normal((n, 2)); nz = nz * .75 + nz[:, :1] * .5; out = np.zeros((n, 2)); ctr = np.geomspace(min(f) * .7, max(f) * 1.5, 9)
    for k, fc in enumerate(ctr): out += bp(nz, fc / 1.35, fc * 1.35, 1) * np.exp(-(np.log2(c / fc) / (.55 * q)) ** 2)[:, None]
    p = np.linspace(-w, w, n); out *= np.stack([np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)], 1); return nrm(fade(out * e[:, None], .01, .02))
def wind(r, d, amp, lo=160, hi=900):
    n = int(d * SR + .5); a = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(amp)), amp); g = np.clip(1 + .30 * slow(n, r, .35, 1), .2, 2); c = r.standard_normal(n); y = np.stack([bp(r.standard_normal(n) * .7 + c * .6, lo, hi, 1) * np.clip(g + .15 * slow(n, r, .25, 1), .1, 2) for _ in (0, 1)], 1); return y * a[:, None]
def purr(r, d=1.5):
    """breathing in and out, 25 glottal puffs a second, chesty"""
    n = int(d * SR + .5); t = tv(d); x = np.zeros(n); f = 25 + 1.8 * np.sin(2 * np.pi * t / 1.3) + .5 * slow(n, r, .1, 1); k = np.flatnonzero(np.diff(np.floor(np.cumsum(f) / SR)) > 0); x[k] = r.uniform(.6, 1, len(k)); g = lambda T: np.exp(-tv(.03) / T)
    puff = np.convolve(x, g(.006))[:n]; y = puff * (lp(r.standard_normal(n), 420) * 3 + bp(r.standard_normal(n), 500, 1500) * .35) + fftconvolve(x, modal([62, 128, 215, 390], [.8, .7, .4, .15], [.012, .011, .008, .005], .06, r))[:n]; breath = .55 + .45 * np.sin(2 * np.pi * t / 1.3 - .6) ** 2; return nrm(fade(y * breath, .15, .25))
def snap(r):
    """rubber strap + brass rim of the goggles"""
    d = .4; y = np.zeros(int(d * SR + .5)); t = tv(d); y += bp(r.standard_normal(len(t)), 700, 5200) * np.exp(-t / .0045) * .9; y += modal([410, 655, 1010], [.45, .3, .2], [.016, .012, .009], d, r) + modal([2230, 3410, 4870], [.10, .07, .05], [.05, .04, .025], d, r) + thud(r, 150, .02, .6)[:int(.35 * SR)].sum() * 0; th = thud(r, 150, .022, .7); y[:len(th)] += th
    i = int(.052 * SR); s = bp(r.standard_normal(len(t)), 900, 4200) * np.exp(-t / .003) * .28; y[i:] += s[:len(t) - i]; return nrm(fade(y, .0005, .08))
def bonk(r):
    """a small hollow wooden hull meets a felt nose"""
    y = wood(r, 385, .9, .4, 1.25); th = thud(r, 170, .03, .8, 600); y[:len(th)] += th; y += modal([1120, 1710], [.10, .05], [.02, .012], .4, r); return nrm(fade(y, .0006, .1))
def squeal(r, d, seedf=520):
    """dry brass gear forced round: stick-slip at a wandering pitch rings brass teeth"""
    n = int(d * SR + .5); u = np.linspace(0, 1, n); f = seedf * np.exp(.35 * u + .10 * np.sin(2 * np.pi * 2.6 * u) + slow(n, r, .05, .05) + .05 * slow(n, r, .012, .5)); ph = np.cumsum(f) / SR; x = (2 * (ph % 1) - 1); jerk = np.clip(slow(n, r, .06, .8) + .75, .06, 1.6) ** 1.3
    jerk = np.convolve(jerk, np.hanning(400) / 200, 'same'); h = modal(np.array([540, 815, 1290, 1730, 2480, 3350]), [.5, .7, .8, .55, .3, .14], [.018, .016, .014, .010, .007, .005], .1, r); y = fftconvolve(x * jerk + r.standard_normal(n) * jerk * .12, h)[:n]; y = lp(y, 3600, 2) * (.35 + .65 * u)
    g = creak(r, d, 14, 38, (150, 260, 415, 700, 1100)); return nrm(fade(nrm(y) * .5 + g * .8, .04, .02))
def clunk(r):
    """a heavy brass wheel drops into its seat; the tower answers"""
    d = 1.6; y = modal(np.array([74, 118, 187, 263, 402, 611, 934, 1430, 2110]) * 1., [.9, .8, .7, .5, .42, .28, .18, .10, .05], [.15, .12, .11, .09, .10, .11, .10, .07, .05], d, r); th = thud(r, 70, .09, 1.3, 500); y[:len(th)] += th * 1.1; n = int(.02 * SR); y[:n] += bp(r.standard_normal(n), 300, 4500) * np.exp(-tv(.02) / .004) * .8
    for a, v in ((.052, .32), (.097, .15)): q = wood(r, 190, v, .3); i = int(a * SR); y[i:i + len(q)] += q
    return nrm(fade(y, .0006, .4))
def ding(r, f=2093.):
    y = modal(f * np.array([1, 1.0015, 2.41, 4.1]), [.5, .15, .12, .05], [.42, .40, .16, .07], 1.6, r); y[:200] += bp(r.standard_normal(200), 2000, 7000) * np.exp(-np.arange(200) / 40) * .06; return nrm(fade(y, .0007, .3))
def tick(r, f=1500, v=1., body=1.):
    """escapement: two tiny metal clicks in a wooden case"""
    d = .14; y = modal(np.array([f, f * 1.73, f * 2.6]) * r.uniform(.99, 1.01, 3), [.35, .25, .12], [.007, .005, .003], d, r) + body * modal([310, 520, 880], [.3, .24, .12], [.014, .010, .007], d, r); i = int(.021 * SR); y[i:] += .35 * y[:-i]; return fade(y, .0004, .03) * v
def bigtick(r, tock=False, v=1.):
    f = .86 if tock else 1.; y = modal(np.array([172, 305, 498, 1130, 1840, 2750]) * f, [.55, .5, .35, .22, .15, .07], [.045, .04, .03, .05, .03, .02], .5, r); th = thud(r, 105 * f, .035, .5); y[:len(th)] += th; y[:200] += bp(r.standard_normal(200), 900, 5000) * np.exp(-np.arange(200) / 40) * .25; return fade(y, .0005, .1) * v * .6
def buzz(r, d):
    t = tv(d); f = 100 * (1 + .0015 * slow(len(t), r, .2, 1)); ph = 2 * np.pi * np.cumsum(f) / SR; y = sum(a * np.sin(k * ph + k) for k, a in ((1, .5), (2, 1), (3, .3), (4, .7), (6, .45), (8, .25), (12, .12))); y = y * (1 + .25 * slow(len(t), r, .03, 1)) + bp(r.standard_normal(len(t)), 1500, 5000) * .06 * (np.sin(ph) > .7); return nrm(fade(lp(y, 2600), .06, .08))
def gull(r, calls=4, base=860):
    """herring gull, far: falling yelps, second harmonic strongest, a little rough"""
    out = []
    for c in range(calls):
        d = r.uniform(.24, .34) * (1.35 if c == 0 else 1); t = tv(d); u = t / d; f = base * r.uniform(.96, 1.04) * (1 + .42 * np.sin(np.pi * np.minimum(u * 1.25, 1)) ** 1.2 - .18 * u); ph = 2 * np.pi * np.cumsum(f * (1 + .012 * slow(len(t), r, .012, 1))) / SR
        y = sum(a * np.sin(k * ph) for k, a in ((1, .5), (2, 1), (3, .55), (4, .25), (5, .12))) * (1 + .22 * np.sin(2 * np.pi * 62 * t)) * np.sin(np.pi * u ** .7) ** .8; out += [fade(y, .02, .05), np.zeros(int(r.uniform(.05, .11) * SR))]
    return nrm(lp(hp(np.concatenate(out), 700), 3000, 1))
def shrink(r, d):
    """he gets small: breath through a tiny hole, pitch runs up"""
    t = tv(d); u = t / d; f = 620 * (3.6 ** (u ** 1.25)); ph = 2 * np.pi * np.cumsum(f * (1 + .006 * np.sin(2 * np.pi * 7 * t) * u)) / SR; e = np.sin(np.pi * np.minimum(u * 1.02, 1) ** .7) ** .8; nz = r.standard_normal(len(t)); y1 = np.zeros(len(t)); y2 = 0.; y3 = 0.
    y1 = _reson(nz, f, .994); return nrm(fade((np.sin(ph) * .55 + .10 * np.sin(2 * ph) + nrm(y1) * .75) * e, .02, .05))
@njit(cache=True, nogil=True)
def _reson(x, f, R):
    y = np.zeros(len(x)); a = 0.; b = 0.
    for i in range(len(x)): y[i] = x[i] * (1 - R) + 2 * R * math.cos(2 * math.pi * f[i] / 48000.) * a - R * R * b; b = a; a = y[i]
    return y
def mughum(r, d, f=392.):
    """a cup of tea sings very softly while it has no weight: a rubbed rim, slow beating"""
    t = tv(d); u = t / d; e = sstep(t, 0, .5) * (1 - sstep(t, d - .6, d)); g = f * (1 + .012 * u); ph = 2 * np.pi * np.cumsum(g * (1 + .0012 * slow(len(t), r, .2, 1))) / SR; L = np.sin(ph) + .55 * np.sin(ph * 1.0045 + 1) + .07 * np.sin(2.71 * ph) * (1 + .5 * np.sin(2 * np.pi * 2.3 * t)); R = np.sin(ph) + .55 * np.sin(ph * 1.0045 + 2.4) + .07 * np.sin(2.71 * ph + 1)
    nz = bp(r.standard_normal(len(t)), f * .85, f * 1.18) * 2.2 + bp(r.standard_normal(len(t)), 900, 2600) * .5; return nrm(np.stack([L + nz, R + nz], 1) * e[:, None])
def ceramic(r, f=1650, v=1.):
    return fade(modal(np.array([f, f * 1.62, f * 2.31, f * 3.4]), [.5, .3, .2, .1], [.11, .07, .04, .02], .5, r) + np.r_[bp(r.standard_normal(150), 1000, 6000) * np.exp(-np.arange(150) / 30) * .2, np.zeros(int(.5 * SR) - 150)], .0005, .1) * v * .7
def lapping(r, d, v=1.):
    """calm water against stone and boats"""
    t = tv(d); n = len(t); e = np.clip(.45 + .5 * slow(n, r, .55, 1), .02, 1.6); y = bp(r.standard_normal((n, 2)), 250, 1500, 1) * (e ** 1.5)[:, None] * .12 + bubbles(d, 26 * e ** 2, .002, .012, r, .9, .7) * .75; return y * v
def pinkair(r, d, hi=2500):
    n = int(d * SR + .5); y = 0
    for f, g in ((60, 1.), (180, .7), (500, .45), (1400, .3)): y = y + lp(r.standard_normal((n, 2)), f, 1) * g * (1200 / f) ** .5 * .5
    return lp(hp(y, 45), hi, 1) * .3
def put(b, x, t, g=0., pan=0.):
    x = pan2(x, pan) if x.ndim == 1 else x; i = int(round(t * SR)); j = max(0, -i); i = max(0, i); n = min(len(x) - j, len(b) - i)
    if n > 0: b[i:i + n] += x[j:j + n] * float(db(g))

# ================================================================== the film
def build(EV, D):
    """-> dict of dry stereo buses: out (open air), room (workshop), uw (inside water), tower, and amb_out / amb_room / amb_tower"""
    N = int(round(D * SR)); B = {k: np.zeros((N, 2)) for k in ('out', 'room', 'uw', 'tower', 'big', 'amb_out', 'amb_room', 'amb_tower')}; E = EV; S = lambda *a: seed('fx', *a)
    def P(b, x, t, g, pan=0.): put(B[b], x, t, g, pan)
    # --- hook: the sea bulges, things come loose
    r = S('hook'); P('out', rushing(3.3, [.35, .7, 1, .9, .55, .2], r, 120, 1500, 420, .022), 0, -20); low = lp(r.standard_normal((int(3.2 * SR), 2)), 95, 2); P('out', nrm(fade(low * np.interp(tv(3.2), [0, .5, 1.6, 3.2], [.3, 1, .8, .2])[:, None], .02, .3)), 0, -22)
    for t, d, f0, f1, p, g in ((.04, .75, 20, 48, -.5, -17), (.62, .6, 28, 60, .55, -20), (1.22, .85, 17, 40, -.15, -19), (2.35, .6, 24, 44, .5, -24)): P('out', creak(r, d, f0, f1), t, g - 2, p)
    for t, f, g, p in ((.10, 210, -20, .3), (.46, 160, -20, -.6), (.93, 300, -23, .6), (1.30, 240, -24, -.35)): P('out', wood(r, f), t, g, p)
    P('out', clatter(r, 1.5, np.interp(tv(1.5), [0, .3, 1.5], [18, 16, 5])), .12, -22); P('out', flutter(r, 1.6, [5, 9, 7], [.8, 1, .4], 120, 1500), .25, -25); P('out', flutter(r, 1.5, [9, 12, 8], [.5, 1, .3], 250, 2600, .4), 1.75, -29)
    for t, s, p in ((.30, .8, .3), (.78, .55, -.4), (1.12, .9, .1)): P('out', plop(r, s), t, -25, p)
    P('out', purr(r, 1.75), E['cat'] - .05, -22, -.05); P('out', creak(r, .7, 30, 52, (420, 690, 1040, 1500, 2100)), E['cat'] + .35, -30, -.1)
    P('out', gull(S('g1'), 3), .55, -33, .6); P('out', gull(S('g2'), 4, 780), 2.2, -35, -.7)
    # --- pull-out, workshop, face
    r = S('pull'); P('room', whoosh(r, 1.7, .55, (1700, 700, 220), 1.4), E['pullout'] - .1, -19); P('room', creak(r, .7, 14, 28, (120, 205, 330, 510, 800)), E['face'] - .35, -26, .2)
    P('room', whoosh(S('breath'), .42, .35, (900, 1500, 800), .8, pw=1.2), E['face'] + .02, -33); P('room', creak(r, .55, 26, 40, (520, 840, 1250, 1900, 2600)), E['face'] + .55, -32, .3)
    P('room', plop(r, .45), E['face'] + .8, -34, -.2)
    # --- he pushes the boat down, it slips, bonk
    r = S('push'); a, b = E['push'], E['push_end']; P('room', creak(r, b - a + .08, 34, 74, (330, 520, 800, 1210, 1900)), a, -23, .1); P('room', felt(r), a - .01, -21, .1); P('room', whoosh(r, .2, .8, (500, 1500, 1100), .8), E['bonk'] - .17, -25); P('room', bonk(r), E['bonk'], -11)
    P('room', felt(r, .8), E['bonk'] + .42, -26, .1); P('room', felt(r, .8), E['bonk'] + .55, -28, .1)
    # --- light, goggles, jump, shrink
    r = S('idea')
    for t in E['blinks']: P('room', tick(r, 2300, 1., .3), t, -27, .25); P('room', fade(buzz(r, .2), .02, .08), t + .005, -39, .25)
    P('room', whoosh(r, .16, .8, (700, 1700, 1500), .7), E['goggles'] - .14, -28); P('room', snap(r), E['goggles'], -14); P('room', flap(r, .22, 90, 900), E['crouch'], -27); P('room', flap(r, .16, 110, 1500), E['jump'] - .01, -19); P('room', thud(r, 85, .05), E['jump'], -19); P('room', shrink(r, E['dive'] - E['jump'] - .02), E['jump'] + .04, -23.5); P('room', whoosh(r, .75, .6, (260, 900, 1900), 1.2), E['jump'], -21)
    # --- dive between balls of water
    r = S('dive'); d = E['roof'] - E['dive']; P('out', whoosh(r, d + .15, .88, (500, 1500, 900), 1.6, pw=1.1), E['dive'] - .05, -18); P('out', flutter(r, d, [10, 19, 24], [.3, .8, 1], 180, 2400, .2), E['dive'], -27)
    for t, p in ((.28, -.7), (.68, .75), (1.08, -.6)): P('out', rushing(.5, [0, .25, 1, .3, 0], r, 180, 1500, 900, .016) * np.array([1 - max(0, p), 1 + min(0, p)]), E['dive'] + t - .25, -20)
    def land(t, v, piece=1.):
        q = S('land', round(t, 3)); P('out', felt(q), t, -15 + v, 0); P('out', thud(q, 105 * piece, .055, 1., 450), t, -17 + v); P('out', clatter(q, .30, np.interp(tv(.30), [0, .03, .3], [90, 45, 4]), w=.4), t, -20 + v); P('out', creak(q, .35, 16, 30, (170, 270, 420, 640, 990)), t + .06, -27 + v)
    def leap(t, v=0.): q = S('leap', round(t, 3)); P('out', felt(q, .9), t, -15.5 + v); P('out', whoosh(q, .34, .45, (450, 1500, 700), .9), t + .01, -22 + v); P('out', tile(q), t + .035, -26 + v, .2)
    land(E['roof'], 1.5)
    # --- run over roofs
    air = [(a, b) for a, b in zip(E['takeoffs'], E['landings'])]; busy = air + [(E['tip'] - .15, E['pullup'] + .12), (E['leap'], E['splash'])]; t = E['run'] + .06; k = 0
    while t < E['leap'] - .05:
        if not any(a - .07 < t < b + .09 for a, b in busy):
            q = S('step', k); P('out', felt(q, q.uniform(.75, 1)), t, -19, .12 * (-1) ** k); P('out', tile(q, None, q.uniform(.5, 1)), t + .008, -25.5, .2 * (-1) ** k)
            if q.uniform() < .45: P('out', tile(q, q.uniform(1500, 2300), .6), t + q.uniform(.05, .09), -29, q.uniform(-.5, .5))
        k += 1; t += .148 if t < E['sprint'] else .124
    for t in E['takeoffs']: leap(t)
    for t in E['landings']: land(t, 0.)
    leap(E['leap'], 3.5); r = S('tip'); P('out', creak(r, .8, 12, 34, (130, 215, 350, 560, 900)), E['tip'] - .05, -17, .1); P('out', clatter(r, .75, np.interp(tv(.75), [0, .12, .75], [10, 55, 6]), w=.5), E['tip'] + .02, -18.5); P('out', whoosh(r, .4, .4, (400, 1100, 400), .9), E['tip'] + .05, -23); P('out', felt(r), E['tip'] + .30, -17, .1)
    for j, a in enumerate((.62, .93, 1.21)): P('out', tile(r, 1250 + 200 * j, .5), E['tip'] + a, -30, .3)
    P('out', purr(S('cat2'), .95), E['cat2'] - .1, -20, .35); P('out', flap(r, .2, 90, 1100), E['pullup'], -23); P('out', clatter(r, .12, 30., w=.3), E['pullup'] + .01, -27)
    P('out', wind(S('w1'), E['splash'] - E['run'] + .1, [.5, .8, .7, .4, .5, 1, 1.2], 180, 800), E['run'], -22); P('out', whoosh(r, .52, .85, (500, 1300, 1700), 1.1), E['leap'], -21)
    # --- into the water ball, inside, out
    r = S('splash'); P('out', splash(r, 1.6, 1.15) * (1 - .93 * sstep(tv(1.6), .10, .22))[:, None], E['splash'], -10); P('uw', splash(r, 1.6, 1.3), E['splash'] + .02, -13); d = E['burst'] - E['splash']; t = tv(d + .05)
    P('uw', bubbles(d + .05, 260 * np.exp(-t / .35) + 16 + 45 * sstep(t, d - .5, d), .0025, .016, r, .9, .55, (.05, .3)) , E['splash'] + .04, -17); P('uw', nrm(fade(lp(r.standard_normal((len(t), 2)), 170, 2) * (1 + .4 * slow(len(t), r, .4, 1))[:, None], .15, .1)), E['splash'], -21)
    for j, a in enumerate(np.linspace(.62, d - .35, 6)):  # chains of bubbles from puffed cheeks
        q = S('chain', j); m = q.integers(4, 9); x = _bub(int(.9 * SR), np.sort(q.uniform(0, .35, m)), q.uniform(.0035, .009, m), q.uniform(.4, 1, m), q.uniform(.1, .35, m), q.normal((-1) ** j * .2, .15, m)); P('uw', nrm(x), E['splash'] + a, -19 - 2 * (j % 2))
    for a in (.95, 1.55, 2.02): P('uw', whoosh(r, .3, .4, (260, 520, 300), .8, .6 if a > 1.2 else -.6), E['splash'] + a, -27)
    P('out', splash(S('burst'), 1.7, .95), E['burst'], -11); P('out', bubbles(1.6, 60 * np.exp(-tv(1.6) / .5), .0009, .0035, r, 1., .7), E['burst'] + .15, -20)
    # --- the sheet fills, he sails
    r = S('sail'); P('out', flap(r, .30, 60, 1900, k=.03), E['sail'], -9.5); P('out', flap(r, .22, 90, 1900), E['sail'] + .13, -17); d = E['lantern'] - E['sail']; P('out', flutter(r, d, [11, 6, 5, 6, 10], [1, .45, .3, .45, .9], 110, 1500, .35), E['sail'] + .1, -23); P('out', creak(r, .6, 24, 40), E['sail'] + .22, -26, .2); P('out', wind(r, d + .3, [.5, 1, 1.1, 1, 1.25, .5], 200, 1100), E['sail'] - .15, -17)
    P('out', gull(S('g3'), 5), E['sail'] + 1.15, -30, .75); P('out', gull(S('g4'), 3, 800), E['sail'] + 2.4, -32, -.6)
    # --- clockwork room
    r = S('lantern'); P('tower', thud(r, 90, .07, 1.2), E['lantern'] + .10, -14); P('tower', wood(r, 150, 1.), E['lantern'] + .10, -17); P('tower', felt(r), E['lantern'] + .27, -17, .2); P('tower', wood(r, 210, .8), E['lantern'] + .29, -23, .25); P('tower', felt(r), E['lantern'] + .42, -20, .3); P('tower', flap(r, .3, 80, 1100), E['lantern'] + .16, -20)
    t = E['lantern'] + .4; k = 0
    while t < E['turn'] + .1: P('tower', bigtick(S('bt', k % 4), k % 2 == 1), t, -17.5 if t < E['gear'] else -21 if t < E['oh'] else -24, .3 * (-1) ** k); P('tower', tick(S('st', k), 2600, .8, .2), t + E['beat'] / 2, -30, .5); k += 1; t += E['beat']
    a = E['gear']; P('tower', buzz(r, E['turn'] - a + .15), a - .05, -33, .15)
    n = int((E['turn'] - E['lantern']) * SR); g = np.zeros(n); g[::int(.05 * SR)] = 1; gg = fftconvolve(g, modal([1900, 2950, 4100], [.3, .2, .1], [.004, .003, .002], .03))[:n]; P('tower', nrm(fade(gg * (1 + .4 * slow(n, r, .1, 1)), .2, .2)), E['lantern'] + .1, -38, -.4)
    q = S('gulp'); x = _bub(int(.4 * SR), np.array([.0, .085]), np.array([.0085, .0062]), np.array([1., .55]), np.array([.24, -.10]), np.zeros(2)); P('tower', nrm(lp(x, 1200)), E['gulp'], -20)
    # --- turning it
    a, b = E['squeal'], E['squeal_end']; P('tower', squeal(S('sq'), b - a), a, -17, .05); P('tower', creak(S('strain'), b - E['turn'] - .1, 10, 26, (95, 160, 260, 410, 640)), E['turn'] + .05, -16, -.1); P('tower', felt(S('grip')), E['turn'] - .02, -21); P('tower', felt(S('grip2')), E['turn'] + .14, -22, .1)
    P('tower', clunk(S('cl')), E['clunk'], -7.5); P('tower', ding(S('ding'), 2093.), E['ding'], -26, .15)
    # --- silence: one drop, two ticks
    P('tower', drop(S('drop'), 1568), E['drop'] - .006, -28.5, -.25)
    for t, v in E['silent_ticks']: P('tower', tick(S('sil', t), 1500, 1., .9), t, v, .3)
    # --- everything falls
    r = S('fall'); a = E['fall']; c = E['crash']; d = c - a; P('out', whoosh(r, d + .12, .93, (240, 700, 420), 1.7, pw=1.5), a, -12); P('out', wind(r, d + .3, [0, .4, 1, .6], 500, 3000), a, -20); P('out', clunk(S('rel')) [:int(.2 * SR)] * .5, a, -24); f = tv(d); w = np.sin(2 * np.pi * np.cumsum(1250 * (1 - .5 * (f / d) ** 1.5)) / SR) * (f / d) ** 1.5 * .5; P('out', fade(w * (1 + .3 * slow(len(f), r, .02, 1)), .05, .05), a, -33, -.3)
    k = 0
    for t in np.sort(S('pat').uniform(0, 1, 34)) ** .8 * (E['settle'] - E['first_land']) + E['first_land']:
        q = S('hit', k); p = q.uniform(-.8, .8); kind = q.uniform(); k += 1
        P('out', (wood(q, q.uniform(140, 380)) if kind < .4 else tile(q) if kind < .75 else thud(q, q.uniform(80, 140), .05)), t, q.uniform(-21, -14) - (2 if t > c else 0), p)
    P('out', wood(S('fl'), 170), E['first_land'], -12, -.3); P('out', thud(S('fl2'), 95, .06), E['first_land'], -12, -.3); P('out', clatter(r, 1.1, np.interp(tv(1.1), [0, .4, 1.1], [12, 60, 8])), E['first_land'], -15)
    h = E['crash_hits']; P('big', crash(S('crash'), [(x - c, w) for x, w in h]), c, -4.5)
    for t, p in ((.52, -.5), (.78, .6), (1.02, -.2)): q = S('boat', t); P('out', plop(q, 2.6), c + t, -13, p); P('out', wood(q, 130, .8), c + t, -18, p); P('out', creak(q, .5, 18, 36), c + t + .08, -23, p)
    # --- quay
    r = S('quay'); q = E['quay']; P('out', flap(r, .28, 70, 1300), E['cat_land'], -13, -.1); P('out', thud(r, 120, .04), E['cat_land'], -15, -.1); P('out', creak(r, .4, 26, 44), E['cat_land'] + .1, -24, -.1)
    for j, (a, p) in enumerate(((.18, .4), (.31, .1), (.36, .5))):
        t = q + a; h = .30; v = 0.
        while h > .06: x = S('or', j, round(h, 3)); P('out', thud(x, 165 + 25 * j, .022, 1., 900), t, -17 - v, p); P('out', wood(x, 420, .4, .2, .5), t, -25 - v, p); t += h; h *= .66; v += 3.; p += .06
    k = 0
    for t in np.sort(S('fish').uniform(0, 1, 15)) * (E['calm'] - q + .15) + q + .12: x = S('fishp', k); P('out', plop(x, x.uniform(.45, 1.1)), t, x.uniform(-22, -15), x.uniform(-.8, .8)); k += 1
    P('out', flap(r, .20, 130, 1800), E['umbrella'], -17, .45); P('out', tick(r, 1300, 1., 1.), E['umbrella'] + .13, -22, .45)
    # --- calm harbour (bells are in the score, tuned to it)
    for t, p, n_, b in ((.35, .6, 5, 860), (1.25, -.7, 4, 790)): P('out', gull(S('g5', t), n_, b), E['calm'] + t, -29, p)
    for t, p in ((.25, -.4), (1.05, .5), (1.6, -.1)): P('out', creak(S('rock', t), .75, 13, 25, (150, 240, 380, 600, 930)), E['calm'] + t, -29, p)
    P('out', bubbles(1.4, 5., .001, .0028, S('drip'), 1., .2), E['calm'] + .3, -27)
    # --- home: a wet felt shake, 11 flaps a second, drops on wood
    r = S('shake'); a, b = E['shake'], E['shake_end']; d = b - a; P('room', flutter(r, d + .06, [9, 13, 13, 10], [.6, 1, 1, .4], 90, 1500, .5), a, -15); m = tv(d + .5); P('room', bubbles(d + .5, 130 * np.sin(np.pi * np.clip(m / (d + .15), 0, 1)) * (.5 + .5 * np.sin(2 * np.pi * 12 * m)), .0007, .003, r, 1., .8), a, -20)
    for j in range(16): x = S('dr', j); P('room', fade(modal([x.uniform(500, 1100), x.uniform(1300, 2400)], [.4, .2], [.006, .004], .05, x) + thud(x, 200, .008, .3)[:int(.05 * SR)], .0005, .02), a + x.uniform(.08, d + .45), x.uniform(-30, -23), x.uniform(-.8, .8))
    P('room', felt(r), E['home'] + .12, -20, .2); P('room', whoosh(S('proud'), .5, .5, (500, 800, 500), .7, pw=1.2), E['shake_end'] + .25, -36)
    # --- the mug
    r = S('mug'); P('room', felt(r, .9), E['joke'] + .10, -23, .1); P('room', felt(r, .9), E['joke'] + .42, -24, .15); a = E['mug']; P('room', ceramic(r, 1480), a, -25, .1); P('room', ceramic(r, 1910, .6), a + .07, -27, .1); P('room', mughum(r, E['end'] - a - .05), a + .05, -34); P('room', plop(r, .5), a + .30, -35, .1); P('room', ceramic(r, 2550), E['spoon'], -31, .3); P('room', ceramic(r, 3120, .5), E['spoon'] + .055, -35, .32); P('room', creak(S('neck'), .5, 18, 28, (200, 320, 500, 760, 1100)), E['mug'] + .55, -33)
    # --- ambience
    r = S('amb'); t = np.arange(N) / SR; x = lambda a, b: sstep(t, a - .12, b)
    o = 1 - x(E['pullout'], E['pullout'] + 1.0) + .16 * x(E['pullout'], E['pullout'] + .8) * (1 - x(E['crouch'], E['dive'])) + x(E['dive'] - .1, E['dive'] + .5) - .8 * (sstep(t, E['splash'], E['splash'] + .08) - sstep(t, E['burst'], E['burst'] + .08)) - .82 * x(E['lantern'], E['lantern'] + .3)
    o += -.13 * sstep(t, E['clunk'], E['clunk'] + .25) + .95 * sstep(t, E['fall'], E['fall'] + .2) - .90 * x(E['home'], E['home'] + .3); o = np.clip(o, 0, 1.2)
    calm = sstep(t, E['calm'] - .6, E['calm'] + .2) * (1 - sstep(t, E['home'], E['home'] + .4)); B['amb_out'] += (pinkair(r, D, 1800) * .055 + lapping(r, D) * (.030 + .075 * calm)[:, None]) * o[:, None]
    m = x(E['pullout'] + .3, E['pullout'] + 1.3) * (1 - x(E['dive'] - .2, E['dive'] + .1)) + x(E['home'], E['home'] + .25); B['amb_room'] += pinkair(S('rt'), D, 700) * .040 * m[:, None]
    for k in range(int(D / (2 * E['beat'])) + 1):
        a = k * 2 * E['beat']; i = min(N - 1, int(a * SR))
        if m[i] > .3: put(B['amb_room'], tick(S('wall', k), 1250 if k % 2 else 1420, 1., 1.) * m[i], a, -30, -.55)
    for j, a in enumerate((E['face'] + .2, E['tries'] + 1.0, E['home'] + 1.35)):  # sparrows behind the window
        q = S('sp', j); u = tv(.09); y = np.concatenate([np.r_[np.sin(2 * np.pi * np.cumsum(q.uniform(3300, 4100) * (1 + .15 * np.sin(np.pi * u / .09 * q.uniform(.7, 1.4)))) / SR) * np.hanning(len(u)), np.zeros(int(q.uniform(.04, .1) * SR))] for _ in range(4)]); put(B['amb_room'], lp(y, 3500, 1), a, -43, -.8)
    tw = sstep(t, E['lantern'], E['lantern'] + .2) * (1 - sstep(t, E['fall'], E['fall'] + .1)) * (1 - .35 * sstep(t, E['clunk'], E['clunk'] + .3)); B['amb_tower'] += pinkair(S('tw'), D, 500) * .036 * tw[:, None]
    return B
