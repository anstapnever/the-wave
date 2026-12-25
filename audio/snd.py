"""Sound generators for the film: fire, coins, armour, dragon, machine, tea. No samples. Everything returns mono or stereo at 48 kHz."""
import math
import numpy as np
from numba import njit
from scipy.signal import fftconvolve
from synth import SR, tv, seed, bp, lp, hp, pts, sstep, fade, nrm, pan2, slow, modal, db, kweight
from ud_lib import bubbles, splash, drop, plop, creak, whoosh, thud, flap, flutter, ceramic, tick, _reson

def curve(n, *p): return np.interp(np.linspace(0, 1, n), [a for a, _ in p], [b for _, b in p])
def add(b, x, t, g=1.):
    if x.ndim == 1 and b.ndim == 2: x = pan2(x, 0)
    i = int(round(t * SR)); n = min(len(x), len(b) - i)
    if n > 0 and i >= 0: b[i:i + n] += x[:n] * g
def st(x): return pan2(x, 0) if x.ndim == 1 else x
def level(x, win):
    """loudest window, K-weighted, dB (LUFS scale)"""
    x = st(x); w = int(win * SR)
    if len(x) < w + 2: x = np.pad(x, ((0, w + 2 - len(x)), (0, 0)))
    c = np.cumsum(np.r_[np.zeros((1, 2)), kweight(x) ** 2], 0); h = max(1, w // 8); i = np.arange(0, len(x) - w, h)
    return -.691 + 10 * math.log10(((c[i + w] - c[i]).sum(1) / w).max() + 1e-14)

# ------------------------------------------------------------------ coins: modal discs, thousands of hits
RAT = np.array([1., 1.73, 2.33, 3.91, 4.11, 6.30])      # free thin disc: (2,0) (0,1) (3,0) (1,1) (4,0) (5,0)
@njit(cache=True, fastmath=True, nogil=True)
def _discs(n, t0, f, amp, tau, pan, soft, rat, ph):
    y = np.zeros((n, 2))
    for k in range(len(t0)):
        i0 = int(t0[k] * 48000.); L = amp[k] * math.cos((pan[k] + 1) * math.pi / 4); R = amp[k] * math.sin((pan[k] + 1) * math.pi / 4)
        if i0 < 0: continue
        for m in range(len(rat)):
            fm = f[k] * rat[m] * (1 + .012 * math.sin(k * 7.1 + m * 3.3)); w = 2 * math.pi * fm / 48000.
            if fm > 11500: break
            tm = tau[k] / (1 + .55 * m); a = (.35 + .65 * abs(math.sin(k * 2.7 + m * 1.9))) / (1 + (fm / soft[k]) ** 2)
            q = min(n - i0, int(tm * 6.5 * 48000)); r = math.exp(-1. / (tm * 48000.)); c = 2 * r * math.cos(w); y1 = a * math.sin(ph[k] - w) / r; y2 = a * math.sin(ph[k] - 2 * w) / (r * r); at = 14.
            for i in range(q):
                v = c * y1 - r * r * y2; y2 = y1; y1 = v; s = v * (i / at if i < at else 1.)
                y[i0 + i, 0] += L * s; y[i0 + i, 1] += R * s
    return y
def coins(d, rate, r, f=(1250, 3600), ring=(.010, .055), lively=.07, soft=3600., width=.6, pan=0., mass=.5, tail=.35, kids=1.6):
    """rate: hits per second, scalar or curve. Most coins are damped by their neighbours, a few (lively) ring. mass: the dull shove of the whole pile."""
    n = int(d * SR + .5); t = np.arange(n) / SR
    rt = np.broadcast_to(np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(rate)), rate) if np.ndim(rate) else float(rate), (n,)).copy()
    clump = np.clip(1 + .55 * slow(n, r, .05, 1) + .35 * slow(n, r, .17, 1), .08, 3); c = np.cumsum(rt * clump) / SR; N = r.poisson(c[-1])
    at = np.interp(np.sort(r.uniform(0, c[-1], N)), c, t); A = np.minimum(r.pareto(1.9, N) + .12, 7.) / 7.
    T0, AA = [at], [A]
    for _ in range(2):                                   # every hit knocks on a few neighbours
        k = r.poisson(kids, len(at)); src = np.repeat(np.arange(len(at)), k); at = at[src] + r.gamma(1.6, .012, len(src)); A = A[src] * r.uniform(.2, .75, len(src)); T0.append(at); AA.append(A); kids *= .5
    t0 = np.concatenate(T0); a = np.concatenate(AA); M = len(t0); size = r.beta(1.6, 2.2, M); F = f[0] * (f[1] / f[0]) ** size; a = a * (F / f[0]) ** -.55
    ta = np.exp(r.uniform(math.log(ring[0]), math.log(ring[1]), M)); lv = r.uniform(0, 1, M) < lively; ta = np.where(lv, r.uniform(.10, .34, M), ta); a = np.where(lv, a * .55, a)
    nn = n + int(tail * SR); y = _discs(nn, t0, F, a, ta, np.clip(pan + r.normal(0, width, M), -1, 1), soft * (.5 + a ** .4), RAT, r.uniform(0, 1.5, M)); y = y / (np.sqrt((y ** 2).mean()) * 8 + 1e-9)
    if mass:                                             # bodies of the coins and the pile: dull, granular
        g = np.zeros(nn); i = (t0 * SR).astype(int); ok = i < nn; np.add.at(g, i[ok], (a ** .8 * r.choice([-1., 1.], M))[ok]); m = fftconvolve(g, np.exp(-tv(.05) / .008) * lp(r.standard_normal(int(.05 * SR)), 1300))[:nn]
        e = np.convolve(np.abs(m), np.hanning(1200) / 600, 'same'); rum = np.stack([bp(r.standard_normal(nn), 130, 620, 1) for _ in (0, 1)], 1) * e[:, None]
        q = bp(m, 170, 1500, 1); q = q / (np.sqrt((q ** 2).mean()) * 8 + 1e-9); rum = rum / (np.sqrt((rum ** 2).mean()) * 8 + 1e-9); y = y + mass * (pan2(q, pan) + .6 * rum)
    return fade(np.tanh(nrm(lp(y, 9000, 1), 1.6)), .001, .08)
def coin(r, f=2300, v=1., hops=4, first=.0, ring=.32, roll=0.):
    """one coin drops, hops and settles (roll: seconds of the final whirl)"""
    t, dt, a = [first], .16, [1.]
    for _ in range(hops): t.append(t[-1] + dt); a.append(a[-1] * .55); dt *= .62
    if roll:
        q = t[-1] + .03; e = q + roll; p = .055
        while q < e: t.append(q); a.append(.22 * (1 - (q - e + roll) / roll) ** .5 + .05); p = max(.014, p * .93); q += p
    n = int((t[-1] + 1.4) * SR); k = len(t); y = _discs(n, np.array(t), np.full(k, float(f)), np.array(a), np.full(k, ring) * r.uniform(.7, 1.1, k), np.zeros(k), np.full(k, 2600.), RAT, r.uniform(0, 1.5, k)); return nrm(fade(y, .0005, .2), v)

# ------------------------------------------------------------------ fire
def fire(d, env, r, bright=1., crack=1., low=1.):
    """a big burning jet: rumble, fluttering body, torn edges, crackle. env: points over 0..1 of its length"""
    n = int(d * SR + .5); e = curve(n, *env); fl = lambda s, k, lo=.12: np.clip(1 + k * slow(n, r, s, 1), lo, 2.4)
    c = r.standard_normal(n); nz = lambda k: np.stack([c * k + r.standard_normal(n) * (1 - k * k) ** .5 for _ in (0, 1)], 1)
    puff = fl(.055, .42) * fl(.19, .22); y = nrm(lp(nz(.85), 95, 3)) * (fl(.05, .5) * puff)[:, None] * 1.0 * low
    y += nrm(bp(nz(.6), 95, 420, 1)) * (fl(.032, .45) * puff)[:, None] * 1.25 + nrm(bp(nz(.35), 380, 1500, 1)) * np.stack([fl(.021, .42), fl(.021, .42)], 1) * puff[:, None] * .85
    y += nrm(bp(nz(.2), 1400, 6500, 1)) * np.stack([fl(.013, .45), fl(.013, .45)], 1) * (puff ** 1.5)[:, None] * .34 * bright
    y *= (e ** .9)[:, None]
    if crack: y += crackle(d, 70 * crack * e, r)[:n] * .9 * np.sqrt(e)[:, None]
    return fade(np.tanh(nrm(y) * 1.7), .0006, .02)
def crackle(d, rate, r, width=.7):
    n = int(d * SR + .5); c = np.cumsum(np.broadcast_to(rate, (n,))) / SR; N = r.poisson(c[-1]); x = np.zeros((4, n + 4000, 2)); at = np.interp(r.uniform(0, c[-1], N), c, np.arange(n)).astype(int); a = np.minimum(r.pareto(1.5, N) + .1, 8) / 8; p = np.clip(r.normal(0, width, N), -1, 1); k = r.integers(0, 4, N)
    np.add.at(x, (k, at, 0), a * np.cos((p + 1) * np.pi / 4)); np.add.at(x, (k, at, 1), a * np.sin((p + 1) * np.pi / 4)); y = 0
    for i, (f0, f1, ta) in enumerate(((500, 2200, .0032), (900, 4200, .0016), (1800, 7000, .0008), (260, 1200, .007))): m = int(ta * 7 * SR); y = y + fftconvolve(x[i], (nrm(bp(r.standard_normal(m), f0, f1, 1)) * np.exp(-np.arange(m) / SR / ta))[:, None], axes=0)[:n]
    return y
def ignite(r, d=.9, f=70):
    """whoomp: the air catches"""
    t = tv(d); e = np.minimum(t / .035, 1) * np.exp(-np.maximum(t - .035, 0) / .22); y = lp(r.standard_normal((len(t), 2)), 240, 2) * e[:, None] * 4 + (np.sin(2 * np.pi * np.cumsum(f * (1 + .9 * np.exp(-t / .06))) / SR) * e)[:, None] * .9 + bp(r.standard_normal((len(t), 2)), 400, 2600, 1) * (np.minimum(t / .05, 1) * np.exp(-t / .16))[:, None] * .7; return nrm(fade(y, .001, .2))
def plate_ring(x, f, tau, r):
    """metal excited by a sound next to it"""
    f = np.asarray(f, float); return fftconvolve(x, modal(f, r.uniform(.5, 1, len(f)), tau, max(np.max(tau) * 5, .1), r))[:len(x)]
def sizzle(r, d):
    """red-hot iron in water: scream of steam, boiling, sputter, a last fizz"""
    n = int(d * SR + .5); t = np.arange(n) / SR; e = np.minimum(t / .012, 1) * (.75 * np.exp(-t / .16) + .62 * np.exp(-t / .42)); g = np.clip(1 + .55 * slow(n, r, .011, 1), .1, 2.5)
    y = np.stack([bp(r.standard_normal(n), 2300, 9500, 1) for _ in (0, 1)], 1) * (e * g)[:, None] + np.stack([bp(r.standard_normal(n), 700, 2600, 1) for _ in (0, 1)], 1) * (e * np.clip(1 + .6 * slow(n, r, .03, 1), .1, 2.5))[:, None] * .6
    sp = np.clip(slow(n, r, .02, 1) - .5, 0, 2) * np.exp(-t / .6) * .8; y += bp(r.standard_normal((n, 2)), 1500, 7000, 1) * sp[:, None] * .5
    y = nrm(y) + bubbles(d, 380 * np.exp(-t / .5) * sstep(t, .0, .08) + 1, .002, .017, r, 1.0)[:n] * .5; return nrm(fade(y, .001, .15))
def steam(r, d, lo=900, hi=8000, a=.02, k=.3):
    n = int(d * SR + .5); t = np.arange(n) / SR; e = np.minimum(t / a, 1) * np.exp(-np.maximum(t - a, 0) / k); c = hi * (.35 + .65 * np.exp(-t / (k * .8))); nz = r.standard_normal((n, 2)); y = bp(nz, lo, hi, 1) * (e * np.clip(1 + .25 * slow(n, r, .012, 1), .2, 2))[:, None] + bp(nz, lo * .35, lo * 1.4, 1) * (e ** .7)[:, None] * .45
    return nrm(fade(y, .002, .08))

# ------------------------------------------------------------------ armour
PL = np.array([1, 1.52, 1.97, 2.58, 3.15, 3.94, 5.21, 6.6])
def plate(r, f=520, v=1., tau=.05, d=None, click=.5, hollow=.0):
    """a formed steel plate is struck; worn on a padded body, so it is short"""
    d = d or max(.12, tau * 7); y = modal(f * PL * r.uniform(.965, 1.035, 8), np.array([.6, .75, .6, .5, .34, .24, .13, .07]) * r.uniform(.5, 1.2, 8), tau / (1 + .28 * np.arange(8)), d, r)
    m = int(.006 * SR); y[:m] += bp(r.standard_normal(m), 900, 6000, 1) * np.exp(-np.arange(m) / 60) * click
    if hollow: h = modal([f * .42, f * .63], [hollow, hollow * .6], [tau * .8, tau * .5], d, r); y += h
    return fade(y, .0005, .03) * v
def mail(r, d, rate, v=1.):
    """chain mail: a soft cloud of tiny rings"""
    n = int(d * SR + .5); c = np.cumsum(np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(rate)), rate)) / SR; N = r.poisson(c[-1]); t0 = np.interp(np.sort(r.uniform(0, c[-1], N)), c, np.arange(n) / SR)
    y = _discs(n + 6000, t0, r.uniform(2600, 5200, N), r.uniform(.1, 1, N) ** 2, r.uniform(.006, .022, N), np.clip(r.normal(0, .3, N), -1, 1), np.full(N, 3500.), RAT, r.uniform(0, 1.5, N)); return nrm(fade(y, .002, .03), v) if N else y
def step(r, v=1., f=1., loose=1., d=.45):
    """an armoured foot: heel, sole, then the plates follow the body. impact at 0"""
    y = np.zeros((int(d * SR), 2)); add(y, thud(r, 92 * f, .045, .95, 900), 0); m = tv(.07); add(y, bp(r.standard_normal(len(m)), 260, 2400, 1) * np.minimum(m / .001, 1) * np.exp(-m / .014) * .55, 0)
    add(y, plate(r, 330 * f * r.uniform(.94, 1.06), .42, .034, hollow=.5), .0)
    for a, fr, g in ((.018, 610, .26), (.047, 465, .30), (.071, 880, .16), (.11, 540, .13)): add(y, pan2(plate(r, fr * f * r.uniform(.9, 1.1), g * loose * r.uniform(.6, 1.2), .026), r.uniform(-.3, .3)), max(0, a + r.normal(0, .006)))
    add(y, mail(r, .2, (180, 500, 60), .10 * loose), .01); return nrm(fade(y, .0006, .05), v)
def heap(r, d=1.3, k=16, f=(260, 900), v=1.):
    """a suit of armour collapses: big plates first, then the small ones bounce and settle"""
    y = np.zeros((int(d * SR), 2)); add(y, thud(r, 78, .07, 1., 700), 0); t = 0.
    for i in range(k):
        u = i / k; fr = f[0] * (f[1] / f[0]) ** (.75 * u + .25 * r.uniform()); g = (1 - .75 * u) * r.uniform(.5, 1); x = plate(r, fr, g, .055 * (1.3 - u), hollow=.6 * (1 - u)); p = r.uniform(-.6, .6); add(y, pan2(x, p), t)
        add(y, pan2(plate(r, fr * 1.02, g * .4, .03), p), t + r.uniform(.05, .12)); t += r.uniform(.4, 1.6) * d * .72 / k
    add(y, mail(r, d * .7, (700, 500, 200, 40), .22), .0); return nrm(fade(y, .0006, .15), v)
def visor(r, f=640, shut=True, v=1.):
    """a helmet visor swings: hinge squeak, then steel on steel. the contact is at 0 for shut, the pop is at 0 for open"""
    if shut: y = np.zeros((int(.5 * SR), 2)); add(y, plate(r, f, .8, .055, .45, 1., .8), 0); add(y, plate(r, f * 1.61, .35, .03), .001); add(y, plate(r, f * 1.04, .30, .03), .043); add(y, plate(r, f * .98, .13, .025), .078); add(y, thud(r, 170, .02, .5), 0); return nrm(fade(y, .0005, .06), v)
    y = np.zeros((int(.7 * SR), 2)); add(y, pop(r, f * .62), 0, .85); add(y, plate(r, f, .32, .03, click=.8), .001); add(y, squeak(r, .13, f * 1.5, f * 2.3, .6), .03, .16); add(y, plate(r, f * 1.25, .42, .07, hollow=.4), .172); add(y, plate(r, f * 1.27, .15, .04), .225); return nrm(fade(y, .0005, .06), v)
def pop(r, f=420):
    """a cork leaves a bottle"""
    t = tv(.16); g = f * (1 + 1.1 * np.minimum(t / .035, 1)); y = np.sin(2 * np.pi * np.cumsum(g) / SR) * np.minimum(t / .0012, 1) * np.exp(-t / .018) + .25 * bp(r.standard_normal(len(t)), 500, 3500, 1) * np.exp(-t / .005); y += .5 * np.sin(2 * np.pi * np.cumsum(g * .5) / SR) * np.exp(-t / .026) * np.minimum(t / .002, 1); return nrm(fade(y, .0004, .03))
def squeak(r, d, f0, f1, rough=.5, wob=.03, modes=(720, 1180, 1750, 2600)):
    """dry joint: stick-slip saw at a wandering pitch rings a small body"""
    n = int(d * SR + .5); u = np.linspace(0, 1, n); f = f0 * (f1 / f0) ** (u ** .8) * np.exp(wob * slow(n, r, .02, 1)); ph = np.cumsum(f) / SR; x = 2 * (ph % 1) - 1; j = np.clip(1 + rough * slow(n, r, .008, 1), .05, 2.2) * np.sin(np.pi * u ** .6) ** .8
    h = modal(modes, [.8, 1, .7, .35], [.010, .008, .006, .004], .06, r); y = fftconvolve(lp(x, f1 * 3, 1) * j + r.standard_normal(n) * j * .06, h)[:n]; return nrm(fade(lp(y, 5200, 2), .006, .012))
def scrape(r, d, env=((0, 0), (.3, 1), (1, 0)), f=430, rough=1.):
    """steel drags over stone or gold"""
    n = int(d * SR + .5); e = curve(n, *env); x = r.standard_normal(n) * np.clip(slow(n, r, .004, 1) * .8 + .4, 0, 3) ** 1.5 * np.clip(1 + .5 * slow(n, r, .05, 1), .1, 2); y = fftconvolve(bp(x, 200, 6000, 1), modal(f * PL, [.8, 1, .8, .6, .5, .35, .2, .1], .022 / (1 + .2 * np.arange(8)), .14, r))[:n]; return nrm(fade(y * e, .004, .03))

def clang(r, d=2.2):
    """a blade meets scales as hard as an anvil"""
    f = np.array([318, 512, 548, 861, 1240, 1262, 1712, 2290, 2960, 3710, 4620, 5900.]); y = modal(f, [.55, .7, .5, .75, .7, .5, .6, .45, .34, .24, .15, .08], [.16, .20, .19, .24, .22, .20, .17, .14, .11, .09, .06, .04], d, r)
    m = int(.03 * SR); y[:m] += bp(r.standard_normal(m), 700, 8000, 1) * np.exp(-tv(.03) / .005) * 1.6; th = thud(r, 74, .07, 1.5, 700); y[:len(th)] += th; return nrm(fade(y, .0004, .5))
def boing(r, d=1.6, f0=147., r0=10.8, r1=6.6, k=.55):
    """boi-oi-oing: a long bent blade wags; every wag opens and closes its colour. -> sound, times of the extremes"""
    n = int(d * SR + .5); t = np.arange(n) / SR; u = t / d; ph = 2 * np.pi * np.cumsum(r0 + (r1 - r0) * u) / SR; w = np.cos(ph) * np.exp(-t / (k * 1.6)); f = f0 * 2 ** (.26 * w - .10 * u); c = 950 * 2 ** (1.15 * w); p = 2 * np.pi * np.cumsum(f) / SR; y = np.zeros(n)
    for h in range(1, 34): fh = f * h; y += np.sin(p * h + h * h * .13) * (h ** -.35 * np.exp(-(np.log2(fh / c) / .42) ** 2) + .30 * h ** -1.4 + .16 * h ** -.5 * np.exp(-(np.log2(fh / (c * 2.7)) / .3) ** 2)) * np.exp(-t * h * .06)
    e = np.minimum(t / .003, 1) * np.exp(-t / k) * (.62 + .38 * np.abs(np.sin(ph / 2 + .6))); q = 2 * np.pi * np.cumsum(2 ** (.10 * w)) / SR; bl = sum(a * np.sin(q * fr + i) * np.exp(-t / ta) for i, (fr, a, ta) in enumerate(((861, .22, .5), (1240, .18, .4), (1712, .10, .3)))) * (.5 + .5 * np.sin(ph)) * .6
    a = np.flatnonzero(np.diff(np.floor(ph / np.pi)) > 0) / SR; return nrm(fade((y * .5 + bl) * e, .001, .15)), a

# ------------------------------------------------------------------ the dragon
@njit(cache=True, nogil=True)
def _glot(f, jit, alt, oq):
    """glottal flow derivative, every cycle its own strength; alt = period doubling"""
    n = len(f); y = np.zeros(n); ph = 0.; k = 0; a = 1.
    for i in range(n):
        ph += f[i] / 48000.
        if ph >= 1: ph -= 1; k += 1; a = jit[k % len(jit)] * (1. - alt * (k % 2))
        if ph < oq: x = ph / oq; y[i] = a * (2 * x - 3 * x * x) * 1.0
        elif ph < oq + .08: y[i] = -a * (1 - (ph - oq) / .08)
    return y
def voice(r, f, e, forms, jit=.25, alt=.3, breath=.3, oq=.62, drive=2.):
    """forms: (freq curve, R, gain)"""
    n = len(f); g = _glot(f, np.exp(r.normal(0, jit, 997)), alt, oq); nz = r.standard_normal(n); amp = np.convolve(np.abs(g), np.hanning(200) / 100, 'same'); src = g + nz * breath * (.35 + amp); src = np.tanh(src * drive); out = np.zeros(n)
    for fc, R, a in forms: y = _reson(src, np.broadcast_to(np.asarray(fc, float), (n,)).copy(), R); out += y / (np.sqrt((y ** 2).mean()) + 1e-9) * a
    return out * e
def roar(r, d=2.55, peak=2.2):
    """three throats at once (chest, throat, tearing top), breath, floor. starts at 0, breaks off at `peak` and trails"""
    n = int(d * SR + .5); t = np.arange(n) / SR; out = np.zeros((n, 2))
    env = pts(t, (0, 0), (.03, .6), (.12, .9), (.42, 1), (.78, .82), (1.10, 1), (1.55, .90), (1.95, .60), (peak, .24), (peak + .12, .09), (d, 0)); env = env * np.clip(1 + .10 * slow(n, r, .05, 1), .3, 1.4)
    g = pts(t, (0, .60), (.20, 1.05), (.45, 1.42), (.85, 1.12), (1.15, 1.34), (1.6, .98), (1.95, .74), (peak, .55), (d, .42)); mouth = pts(t, (0, .42), (.18, .85), (.5, 1.30), (.9, .92), (1.2, 1.22), (1.65, .90), (2.0, .62), (d, .42))       # "hrr-AAAA-oa-AAoorrh"
    for k, (p, dl) in enumerate(((-.6, .0), (.0, .004), (.6, .009))):
        q = seed('roar', k); j = lambda s, a: np.exp(a * slow(n, q, s, 1)); gr = 1 + .42 * np.sin(2 * np.pi * np.cumsum(23 * j(.08, .16)) / SR + k)
        chest = voice(q, 51 * g * j(.012, .05) * j(.1, .03), env * gr, ((205 * mouth ** .4, .9945, .75), (450 * mouth, .990, 1.1), (900 * mouth, .987, .85), (1750 * mouth ** .7, .984, .42)), .30, .42, .35, .6, 3.)
        throat = voice(q, (112, 131, 124)[k] * g * j(.009, .025) * j(.06, .035), env ** 1.2 * (.65 + .35 * gr), ((520 * mouth, .990, 1.0), (1180 * mouth, .987, .9), (2450 * mouth ** .6, .980, .42), (3500, .975, .16)), .08, .22, .16, .55, 2.2)
        f = (372, 401, 455)[k] * g ** 1.5 * j(.03, .02) * (1 + .035 * np.sin(2 * np.pi * np.cumsum(47 * j(.03, .2)) / SR)); ph = 2 * np.pi * np.cumsum(f) / SR; tear = np.tanh(2.2 * (np.sin(ph) + .6 * np.sin(2.01 * ph + 1) + .35 * np.sin(3.02 * ph))) * np.clip(.8 + .35 * slow(n, q, .05, 1), .1, 1.6) * (.7 + .3 * gr) * env ** 2 * sstep(t, .08, .35)
        tear = bp(tear, 420, 3200, 1); air = bp(q.standard_normal(n), 350, 5200, 1) * env ** 1.3 * gr * (.6 + .4 * j(.02, .5))
        y = chest * .30 + throat * .46 + tear * .85 + nrm(air) * .22; i = int(dl * SR); out += pan2(np.r_[np.zeros(i), y[:n - i]], p) * (.8 if k == 1 else .62)
    sub = np.sin(2 * np.pi * np.cumsum(41 * g ** .6) / SR) * env * .9 + lp(r.standard_normal(n), 85, 3) * env * 5; out = nrm(hp(out, 75, 1)) + .15 * nrm(sub)[:, None]; return fade(np.tanh(hp(out, 28) * 1.7), .002, .1)
def breath(r, d, up=False, v=1., peak=.4):
    """a giant's breath through a long throat"""
    n = int(d * SR + .5); u = np.linspace(0, 1, n); e = np.where(u < peak, sstep(u, 0, peak), 1 - sstep(u, peak, 1)) ** 1.2; k = (.75 + .75 * u) if up else (1.15 - .4 * u); out = np.zeros((n, 2)); flap_ = 1 + .30 * np.sin(2 * np.pi * np.cumsum(19 + 2.5 * slow(n, r, .1, 1)) / SR) * (0.4 if up else 1)
    for p in (-.5, .5):
        nz = r.standard_normal(n); y = 0
        for f, R, g in ((150, .985, 1.), (390, .982, 1.), (860, .975, .75), (1700, .96, .42), (3100, .93, .16)): q = _reson(nz, f * k, R); y = y + q / np.sqrt((q ** 2).mean()) * g
        out += pan2(y * flap_ * e, p)
    return nrm(fade(out, .02, .05), v)
def hum(r, d, f, form=(260, 780, 2100), e=((0, 0), (.15, 1), (.8, .9), (1, 0)), breath_=.12, jit=.05, alt=.0):
    """closed-mouth hum; f = points of its melody in Hz"""
    n = int(d * SR + .5); F = curve(n, *f) * np.exp(.008 * slow(n, r, .05, 1)); y = voice(r, F, curve(n, *e), ((np.full(n, form[0]), .992, 1.), (np.full(n, form[1]), .985, .28), (np.full(n, form[2]), .97, .05)), jit, alt, breath_, .7, 1.2); return nrm(fade(y, .015, .05))
def purr(r, d, f=((0, 21), (1, 30)), e=((0, 0), (.2, 1), (.8, .8), (1, 0))):
    n = int(d * SR + .5); F = curve(n, *f) * np.exp(.05 * slow(n, r, .08, 1)); ph = np.cumsum(F) / SR; k = np.flatnonzero(np.diff(np.floor(ph)) > 0); x = np.zeros(n); x[k] = r.uniform(.6, 1, len(k)); p = np.convolve(x, np.exp(-tv(.04) / .008))[:n]
    y = np.stack([p * (nrm(lp(r.standard_normal(n), 420)) * 1.1 + nrm(bp(r.standard_normal(n), 450, 1700, 1)) * .55) + fftconvolve(x, modal([72, 145, 236, 410, 690], [.7, .8, .6, .35, .15], [.014, .012, .010, .007, .005], .06, r))[:n] for _ in (0, 1)], 1); return nrm(fade(lp(y, 1800, 2) * curve(n, *e)[:, None], .02, .08))

# ------------------------------------------------------------------ machine
def servo(r, d, f0, f1, v=1.):
    """a small toy motor with gears"""
    n = int(d * SR + .5); u = np.linspace(0, 1, n); e = np.minimum(u / .10, 1) * np.minimum((1 - u) / .14, 1); f = (f0 + (f1 - f0) * u) * (.55 + .45 * np.minimum(u / .22, 1) * np.minimum((1 - u) / .25, 1) ** .5) * np.exp(.006 * slow(n, r, .02, 1)); p = 2 * np.pi * np.cumsum(f) / SR
    y = sum(a * np.sin(k * p + k) for k, a in ((1, .5), (2, .8), (3, .35), (4, .4), (6, .22), (9, .10))) * (1 + .22 * np.sin(p / 7)) + .5 * bp(r.standard_normal(n), 900, 3600, 1) * (.6 + .4 * np.sin(p / 2)); return nrm(fade(lp(y, 3400) * e, .004, .01), v)
def hydra(r, d):
    """heavy plates driven by oil: pump, groan, teeth"""
    n = int(d * SR + .5); u = np.linspace(0, 1, n); t = np.arange(n) / SR; e = np.minimum(u / .06, 1) * np.minimum((1 - u) / .05, 1); f = 62 * (1 + .55 * sstep(u, 0, .35) - .25 * sstep(u, .75, 1)); p = 2 * np.pi * np.cumsum(f * np.exp(.01 * slow(n, r, .05, 1))) / SR
    pump = sum(k ** -.7 * np.sin(k * p + k * k) for k in range(1, 26)); pump = bp(pump, 90, 1700, 1) * (1 + .25 * np.sin(p / 4)); y = np.stack([nrm(pump) * .55 + nrm(bp(r.standard_normal(n), 220, 1500, 1)) * .30 * np.clip(1 + .4 * slow(n, r, .03, 1), .2, 2) for _ in (0, 1)], 1); y += nrm(creak(r, d, 26, 58, (130, 214, 330, 505, 800)))[:n, None] * .55
    q = 0.
    while q < d - .08: x = plate(r, 240 * r.uniform(.95, 1.05), .35, .03, hollow=.6); add(y, pan2(x, r.uniform(-.4, .4)), q); q += .105 - .035 * math.sin(math.pi * q / d)
    return nrm(fade(y * e[:, None], .004, .05))
def latch(r, f=300, v=1., big=1.):
    y = np.zeros(int(.6 * SR)); add(y, plate(r, f * 2.6, .4, .02, click=1.), 0); add(y, plate(r, f, .9, .06 * big, hollow=.9), .0); add(y, thud(r, 95, .05, 1. * big), .0); add(y, plate(r, f * 1.7, .3, .03), .034); return nrm(fade(y, .0005, .08), v)
def lever(r, v=1.): y = np.zeros(int(.15 * SR)); add(y, tick(r, 1150, .9, 1.4), 0); add(y, plate(r, 760, .35, .014), .0); return nrm(fade(y, .0004, .02), v)

# ------------------------------------------------------------------ tea
def pour(r, d, f0=520, f1=1500):
    """a stream fills a metal cup: the air column above the tea gets shorter, so the note climbs"""
    n = int(d * SR + .5); u = np.linspace(0, 1, n); e = np.minimum(u / .008, 1) * np.minimum((1 - u) / .06, 1); f = f0 * (f1 / f0) ** (u ** 1.3); b = bubbles(d, 260 * e + 5, .0014, .0085, r, 1.1, .25)[:n]; nz = bp(r.standard_normal(n), 300, 5000, 1) * np.clip(1 + .5 * slow(n, r, .012, 1), .1, 2.2); x = b.mean(1) / (np.abs(b).max() + 1e-9) + nz / np.abs(nz).max() * .6
    y = 0
    for k, R, g in ((1, .994, 1.), (2.9, .985, .45), (4.8, .97, .2)): q = _reson(x, np.minimum(f * k, 9000), R); y = y + q / np.sqrt((q ** 2).mean()) * g
    return nrm(fade((pan2(y, 0) * .22 + nrm(b) * .9 + pan2(nz / np.abs(nz).max(), 0) * .22) * e[:, None], .003, .05))
def goblet(r, f=1480, v=1., tau=.5):
    y = modal(f * np.array([1, 1.004, 2.31, 2.33, 4.02, 6.1]), [.5, .35, .30, .2, .09, .025], np.array([1., .9, .5, .45, .22, .1]) * tau, tau * 5, r); m = 240; y[:m] += bp(r.standard_normal(m), 1200, 7000, 1) * np.exp(-np.arange(m) / 45) * .3; return nrm(fade(y, .0005, .2), v)
def spoon(r, f=2050, v=1.):
    y = ceramic(r, f, 1.); g = goblet(r, f * 1.19, .35, .09); y[:len(g)] += g[:len(y)]; return nrm(y, v)
def mumble(r, d, f0=300., rate=4.6):
    """somebody small talks with a full mouth behind a helmet: syllables, no words"""
    n = int(d * SR + .5); y = np.zeros(n); t = r.uniform(0, .15); base = f0
    while t < d - .3:
        k = int(r.integers(2, 6)); tilt = r.choice([-.18, .22, .1])
        for i in range(k):
            L = r.uniform(.6, 1.1) / rate; m = int(L * SR); u = np.linspace(0, 1, m); f = base * (1 + tilt * (i + u) / k + r.normal(0, .04)) * (1 + .06 * np.sin(np.pi * u)); fm = r.choice([330, 420, 520]); f2 = r.choice([850, 1050, 1300])
            s = voice(r, f, np.sin(np.pi * u ** .7) ** .9, ((np.linspace(fm * .75, fm, m), .990, 1.), (np.linspace(f2 * 1.1, f2, m), .980, .60)), .04, 0., .08, .65, 1.2); j = int(t * SR); q = min(m, n - j)
            if q > 0: y[j:j + q] += s[:q] * r.uniform(.6, 1)
            t += L * r.uniform(.85, 1.05)
        t += r.uniform(.12, .5)
    return nrm(fade(lp(y, 1900), .01, .05))
def sip(r):
    d = .5; n = int(d * SR); u = np.linspace(0, 1, n); f = 900 * (2.0 ** u); y = _reson(r.standard_normal(n) * np.clip(1 + .8 * slow(n, r, .009, 1), 0, 2.5), f, .985) * np.sin(np.pi * u ** 1.2); return nrm(fade(y, .02, .02))
