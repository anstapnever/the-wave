"""Instruments and rooms for the film. Pure numpy / scipy / numba, no samples.
sustained instruments : phrase()  = wavetable of the bow / reed / lip spectrum (4 dynamics) -> late vibrato, drift, glides,
                                    bow or breath noise -> modal wooden body
plucked               : ks()      = Karplus-Strong string with pluck position, finger noise, body
struck                : modal()   = damped modes + mallet noise
rooms                 : room()    = image-source early reflections + band-wise decaying diffuse tail"""
import math, zlib
import numpy as np
from numba import njit
from scipy.signal import butter, sosfilt, sosfiltfilt, fftconvolve
from scipy.ndimage import uniform_filter1d

SR = 48000
def hz(m): return 440. * 2 ** ((np.asarray(m, float) - 69) / 12)
def db(x): return 10 ** (np.asarray(x, float) / 20)
def tv(d): return np.arange(int(d * SR + .5)) / SR
def seed(*a): return np.random.default_rng(zlib.crc32(repr(a).encode()))
def bp(x, lo, hi, o=2): return sosfilt(butter(o, [lo, min(hi, SR * .49)], 'band', fs=SR, output='sos'), x, axis=0)
def lp(x, f, o=2): return sosfilt(butter(o, f, 'low', fs=SR, output='sos'), x, axis=0)
def hp(x, f, o=2): return sosfilt(butter(o, f, 'high', fs=SR, output='sos'), x, axis=0)
def pts(t, *p): return np.interp(t, [a for a, _ in p], [b for _, b in p])
def sstep(t, a, b):
    x = np.clip((t - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def fade(x, a=.0008, b=.02):
    x = x.copy(); n = len(x); s = (-1,) + (1,) * (x.ndim - 1)
    na = min(n, max(2, int(a * SR))); nb = min(n, max(2, int(b * SR)))
    x[:na] *= (.5 - .5 * np.cos(np.linspace(0, np.pi, na))).reshape(s)
    x[-nb:] *= (.5 + .5 * np.cos(np.linspace(0, np.pi, nb))).reshape(s); return x
def nrm(x, p=1.): return x * (p / (np.abs(x).max() + 1e-12))
def pan2(x, p):
    a = (np.clip(p, -1, 1) + 1) * math.pi / 4; return np.stack([x * math.cos(a), x * math.sin(a)], 1) * 1.189
def slow(n, r, step=.25, sd=1.):
    """smooth random curve, one knot per `step` seconds"""
    k = max(4, int(n / SR / step) + 3); return np.interp(np.arange(n) / SR, np.arange(k) * step, r.normal(0, sd, k))

# ------------------------------------------------------------------ kernels
@njit(cache=True, fastmath=True, nogil=True)
def _wt(f, br, tabs):
    n = len(f); L, M = tabs.shape[0], tabs.shape[1] - 1; y = np.empty(n); ph = 0.
    for i in range(n):
        ph += f[i] / 48000.; ph -= math.floor(ph)
        x = ph * M; j = int(x); a = x - j
        b = br[i]; b = 0. if b < 0 else (L - 1.0001 if b > L - 1.0001 else b); k = int(b); c = b - k
        y[i] = (1 - c) * ((1 - a) * tabs[k, j] + a * tabs[k, j + 1]) + c * ((1 - a) * tabs[k + 1, j] + a * tabs[k + 1, j + 1])
    return y

@njit(cache=True, fastmath=True, nogil=True)
def _ks(exc, P, g, s, n):
    y = np.zeros(n); L = int(P - s - .3); D = P - s - L; C = (1 - D) / (1 + D)
    buf = np.zeros(L); w = 0; z1 = 0.; xa = 0.; ya = 0.; ne = len(exc)
    for i in range(n):
        d = buf[w]; v = g * ((1 - s) * d + s * z1); z1 = d
        a = C * v + xa - C * ya; xa = v; ya = a
        o = a + (exc[i] if i < ne else 0.)
        buf[w] = o; w += 1
        if w == L: w = 0
        y[i] = o
    return y

@njit(cache=True, fastmath=True, nogil=True)
def _modal(f, a, tau, ph, n):
    y = np.zeros(n)
    for k in range(len(f)):
        w = 2 * math.pi * f[k] / 48000.
        if w > 2.8: continue
        r = math.exp(-1. / (tau[k] * 48000.)); c = 2 * r * math.cos(w)
        y1 = a[k] * math.sin(ph[k] - w) / r; y2 = a[k] * math.sin(ph[k] - 2 * w) / (r * r)
        for i in range(n):
            y0 = c * y1 - r * r * y2; y[i] += y0; y2 = y1; y1 = y0
    return y

def modal(f, a, tau, d, r=None):
    f = np.atleast_1d(np.asarray(f, float)); k = len(f)
    ph = np.zeros(k) if r is None else r.uniform(0, .5, k)
    return _modal(f, np.broadcast_to(np.asarray(a, float), k).copy(), np.broadcast_to(np.asarray(tau, float), k).copy(), ph, int(d * SR + .5))

# ------------------------------------------------------------------ wooden bodies
def body_ir(kind, sd=0):
    r = seed('body', kind, sd)
    lo, n, q, hill, direct, main = dict(
        violin=(270, 70, 26, 2600, .55, [(278, 1.), (455, 1.1), (545, 1.2)]), viola=(215, 70, 24, 2000, .55, [(225, 1.), (360, 1.), (440, 1.1)]),
        cello=(100, 80, 22, 1500, .55, [(104, 1.), (185, 1.1), (220, 1.)]), bass=(60, 70, 18, 900, .6, [(64, 1.), (108, 1.), (140, .8)]),
        harp=(110, 60, 20, 1200, .7, [(150, .8), (240, .7)]))[kind]
    t = tv(.11); f = np.exp(np.linspace(math.log(lo * 1.7), math.log(7500), n)) * r.uniform(.96, 1.04, n)
    a = r.choice([-1., 1.], n) * r.uniform(.4, 1.1, n) * (.45 + 1.0 * np.exp(-((np.log2(f / hill)) / .55) ** 2) + .35 * (f < 1000)) / (1 + (f / 4500) ** 3)
    f = np.r_[f, [x * r.uniform(.985, 1.015) for x, _ in main]]; a = np.r_[a, [g * 1.1 for _, g in main]]; Q = np.r_[np.full(n, q) * r.uniform(.7, 1.3, n), np.full(len(main), 13.)]
    h = sum(ak * np.exp(-np.pi * fk / qk * t) * np.sin(2 * np.pi * fk * t) * fk / qk for ak, fk, qk in zip(a, f, Q)) * 2 * np.pi / SR * .62
    h[0] += direct; H = np.abs(np.fft.rfft(h, 16384)); fr = np.fft.rfftfreq(16384, 1 / SR); m = (fr > lo) & (fr < 4000)
    return h / np.exp(np.mean(np.log(H[m] + 1e-9)))
_B = {}
def body(kind, k=0):
    if (kind, k) not in _B: _B[kind, k] = body_ir(kind, k)
    return _B[kind, k]

# ------------------------------------------------------------------ spectra: amp(n, f, level 0..1)
def _res(f, *ps): return sum(g / (1 + ((f - c) / w) ** 2) for c, w, g in ps)
def sp_bow(n, f, b): return n ** -1. * np.exp(-f / (1400 + 6800 * b ** 1.4)) * (1 - .35 * np.cos(2 * np.pi * n * .115))
def sp_clar(n, f, b):
    odd = n % 2 == 1; ev = np.clip((f - 900) / 2200, .03, .75)
    return np.where(odd, 1., ev) * n ** -.75 * np.exp(-f / (700 + 1900 * b)) * (.55 + _res(f, (1500, 500, .5), (3000, 700, .25)))
def sp_bsn(n, f, b): return n ** -.30 * (.07 + _res(f, (470, 130, 1.), (1180, 190, .32), (2300, 300, .07))) * np.exp(-f / (900 + 1900 * b))
def sp_horn(n, f, b): return n ** -.35 * np.exp(-(f / (420 + 1500 * b)) ** 1.15) * (.5 + _res(f, (380, 220, .8)))
def sp_acc(n, f, b): return n ** -.62 * np.exp(-f / (1300 + 2400 * b)) * (.45 + _res(f, (620, 250, .6), (1700, 400, .5))) * (1 + .3 * (n % 2))
def sp_flute(n, f, b): return np.where(n == 1, 1., np.where(n == 2, .28 + .5 * b, .5 * n ** -1.7 * (.3 + b))) * np.exp(-f / 5200)
_T = {}
def tables(sp, fmax, L=4, M=4096):
    nh = max(2, min(110, int(15500 / fmax))); key = (sp.__name__, nh, round(float(fmax) / 12))
    if key in _T: return _T[key]
    n = np.arange(1, nh + 1.); r = seed(key); ph = r.uniform(-.5, .5, nh) if sp is not sp_bow else np.zeros(nh); x = np.arange(M + 1) / M; out = []
    for l in range(L):
        a = sp(n, n * fmax / 1.15, l / (L - 1)); a = a / np.sqrt((a ** 2).sum()); out.append((a[:, None] * np.sin(2 * np.pi * n[:, None] * x + ph[:, None])).sum(0))
    _T[key] = np.array(out); return _T[key]

# att, rel s | vibrato cents, rate, delay s | detune cents | noise level, band | base brightness, brightness per dynamic | glide s | body
INST = dict(
    violins=dict(sp=sp_bow, att=.075, rel=.16, vib=21, rate=5.8, late=.22, det=6, nz=.050, nb=(1800, 7500), br=(.35, 2.0), gl=.034, body='violin', ts=.011),
    solo=dict(sp=sp_bow, att=.06, rel=.14, vib=29, rate=5.9, late=.28, det=1, nz=.045, nb=(1800, 8000), br=(.4, 1.9), gl=.05, body='violin', ts=.002),
    violas=dict(sp=sp_bow, att=.085, rel=.18, vib=18, rate=5.5, late=.25, det=6, nz=.05, nb=(1200, 6000), br=(.3, 1.8), gl=.035, body='viola', ts=.012),
    celli=dict(sp=sp_bow, att=.09, rel=.2, vib=14, rate=5.2, late=.25, det=5, nz=.045, nb=(800, 4500), br=(.3, 1.8), gl=.04, body='cello', ts=.012),
    basses=dict(sp=sp_bow, att=.10, rel=.22, vib=8, rate=4.9, late=.3, det=4, nz=.04, nb=(500, 3000), br=(.2, 1.5), gl=.04, body='bass', ts=.012),
    clar=dict(sp=sp_clar, att=.028, rel=.06, vib=4, rate=4.8, late=.35, det=1, nz=.020, nb=(1200, 6000), br=(.2, 2.4), gl=.014, body=None, ts=.002),
    bsn=dict(sp=sp_bsn, att=.022, rel=.07, vib=11, rate=5.2, late=.3, det=1, nz=.018, nb=(500, 3000), br=(.4, 2.2), gl=.014, body=None, ts=.002),
    flute=dict(sp=sp_flute, att=.035, rel=.07, vib=15, rate=5.3, late=.22, det=1, nz=.075, nb=(1800, 7000), br=(.3, 2.2), gl=.016, body=None, ts=.002),
    horn=dict(sp=sp_horn, att=.05, rel=.13, vib=4, rate=4.8, late=.4, det=4, nz=.012, nb=(400, 2500), br=(.2, 2.7), gl=.026, body=None, ts=.006),
    acc=dict(sp=sp_acc, att=.07, rel=.10, vib=0, rate=5, late=9, det=0, nz=.012, nb=(900, 5000), br=(.6, 1.7), gl=.003, body=None, ts=.0))

def phrase(inst, notes, players=1, width=.5, pan=0., dyn=None, key=0):
    """notes: (t, dur, midi, vel, art) one voice; art: ''=normal 's'=spiccato 't'=tremolo 'p'=portamento into it 'c'=scoop from below. -> (t0, stereo)"""
    I = INST[inst]; notes = [tuple(x) + ('',) * (5 - len(x)) for x in notes]; t0 = notes[0][0] - .12
    n = int((max(a + d for a, d, *_ in notes) + I['rel'] * 3 + .15 - t0) * SR); t = np.arange(n) / SR + t0
    fm = float(hz(max(x[2] for x in notes))); T = tables(I['sp'], fm * 1.15); sus = np.ones(n) if dyn is None else dyn(t)
    ng = 1 if players == 1 or I['body'] is None else 3; groups = [np.zeros((n, 2)) for _ in range(ng)]
    reeds = [(0, 1.), (9.5, .8), (-1200, .28)] if inst == 'acc' else [(0, 1.)]
    for p in range(players):
        for rc, rg in reeds:
            r = seed(inst, key, p, rc, [round(x[0], 3) for x in notes], [x[2] for x in notes])
            off = r.normal(0, I['ts']); m = np.full(n, float(notes[0][2])); env = np.zeros(n); vd = np.zeros(n); atk = np.zeros(n); extra = np.zeros(n)
            for a, d, mi, v, art in notes:
                o = a + off + r.normal(0, I['ts'] * .4); i = max(0, int((o - t0) * SR)); prev = m[max(0, i - 1)]; m[i:] = mi; j = min(n, i + int((d + I['rel'] * 5 + .4) * SR)); u = t[i:j] - o; L = len(u); env[j:] = 0
                if 'p' in art: k = int(min(.16, d * .5) * SR); m[i:i + k] = prev + (mi - prev) * sstep(np.arange(k), 0, k)[:len(m[i:i + k])]
                if 'c' in art: extra[i:j] -= 1.1 * np.exp(-u / .045)
                elif inst in ('horn', 'solo'): extra[i:j] -= .28 * np.exp(-u / .03)
                if 's' in art:
                    e = np.minimum(u / .011, 1) * np.exp(-np.maximum(u - .011, 0) / (.05 + .05 * v)) * np.where(u > d + .1, np.exp(-(u - d - .1) / .03), 1)
                else:
                    at = min(I['att'] * (1.35 - .6 * v) * r.uniform(.85, 1.15), max(.02, d * .45)); x = np.clip(u / d, 0, 1)
                    e = sstep(u, 0, at) * (.80 + .27 * np.sin(np.pi * x ** .75) if d > .3 else .95) * np.exp(-np.maximum(u - d, 0) / (I['rel'] * .42))
                    if 't' in art:
                        ph = 2 * np.pi * np.cumsum(r.uniform(5.6, 7.2) + slow(L, r, .2, .5)) / SR + r.uniform(0, 6); e = e * (.28 + .72 * np.abs(np.sin(ph)) ** .6)
                env[i:j] = np.maximum(env[i:j] * (np.exp(-u / (I['rel'] * .35)) if 's' not in art else 1), e * v)
                vl = min(I['late'], d * .28) * r.uniform(.8, 1.2); vd[i:j] = sstep(u, vl, vl + min(.35, d * .38)) * (.25 if 't' in art else 1 if d > .34 else .3)   # the longer the note, the later the vibrato
                atk[i:j] += np.exp(-u / .018) * v * (1 - np.exp(-u / .002))
            k = max(3, int(I['gl'] * SR)); m = uniform_filter1d(uniform_filter1d(m, k), max(3, k // 2)) + extra
            vph = 2 * np.pi * np.cumsum(I['rate'] * r.uniform(.94, 1.06) + slow(n, r, .3, .25)) / SR + r.uniform(0, 6)
            cents = r.normal(0, I['det']) * (1 if players > 1 else .3) + slow(n, r, .3, 2.2) + I['vib'] * r.uniform(.8, 1.2) * vd * np.sin(vph) + rc
            e = env * sus * (1 + .05 * slow(n, r, .09, 1)) * (1 + .10 * vd * np.sin(vph + .8) * (I['vib'] > 6)); f = hz(m + cents / 100)
            br = (I['br'][0] + I['br'][1] * np.clip(env * sus, 0, 1.2)) * (1 + .08 * vd * np.sin(vph + .5)) + .35 * atk
            y = _wt(f, br, T); nz = bp(r.standard_normal(n), *I['nb']); y = y * e + nz * (I['nz'] * e ** .8 + I['nz'] * 2.2 * atk)
            pp = pan + (width * ((p + .5) / players * 2 - 1) + r.normal(0, .04) if players > 1 else 0) + (.12 if rc == 9.5 else -.08 if inst == 'acc' else 0)
            groups[p % ng] += pan2(y * rg / math.sqrt(players), pp)
    out = 0
    for g, x in enumerate(groups):
        if I['body']: x = fftconvolve(x, body(I['body'], g)[:, None], axes=0)[:n]
        out = out + x
    return t0, fade(out, .004, .03)

# ------------------------------------------------------------------ plucked
def pluck(m, v=.7, kind='violin', t60=None, hold=None, pos=.17, r=None, soft=.5):
    f = float(hz(m)); r = r or seed('pl', m, v, kind); P = SR / f
    t60 = t60 or (1.25 if kind == 'harp' else .55) * (260 / f) ** (.55 if kind == 'harp' else .45) * (2.3 if kind == 'harp' else 1.5)
    w = int((1.05 - .65 * v) * (.0011 if kind != 'harp' else .0007) * SR * (330 / f) ** .3) + 3; e = np.hanning(w); e /= e.sum()
    nz = lp(r.standard_normal(int(P) + w), 1500 + 5000 * v); x = np.zeros(int(P * 1.3) + w + 4); x[:w] += e * 9; k = int(pos * P); x[k:k + w] -= e * 9; x[:len(nz)] += nz * .035 * np.hanning(len(nz))
    s = np.clip((.22 if kind == 'harp' else .40) * (f / 440) ** -.15, .05, .49); g = 10 ** (-3 / (f * t60)); d = min(3.2, t60 * 1.25 + .08)
    y = _ks(x, P, g, s, int(d * SR + .5)); t = tv(d)
    tick = bp(r.standard_normal(int(.012 * SR)), 900, 4200) * np.exp(-tv(.012) / .003) * .10 * v; y[:len(tick)] += tick
    if hold: y *= np.where(t > hold, np.exp(-(t - hold) / .035), 1)
    y = fftconvolve(y, body(kind, 1))[:len(y)]; return fade(hp(y, 45), .0004, .05) * v * .62
def pizz(m, v=.7, players=4, kind=None, spread=.35, pan=0., r=None):
    kind = kind or ('violin' if m >= 62 else 'viola' if m >= 55 else 'cello' if m >= 41 else 'bass'); r = r or seed('pz', m, v, pan); out = np.zeros((int(1.7 * SR), 2))
    for p in range(players):
        y = pluck(m + r.normal(0, .045), np.clip(v * r.uniform(.85, 1.1), .05, 1.1), kind, r=r, pos=r.uniform(.13, .24)); i = int(abs(r.normal(0, .0045)) * SR) if p else 0
        n = min(len(y), len(out) - i); out[i:i + n] += pan2(y[:n], pan + spread * ((p + .5) / players * 2 - 1)) * (1 if p else 1.2)
    return out / math.sqrt(players)
def harp(m, v=.6, pan=0., hold=None): return pan2(pluck(m, v, 'harp', pos=.32, hold=hold), pan + (m - 70) * .008)

# ------------------------------------------------------------------ struck
def celesta(m, v=.7, pan=0.):
    f = float(hz(m)); r = seed('cel', m, v); k = (523 / f) ** .35
    y = modal([f, f * 1.0012, f * 2.003, f * 3.99, f * 6.4, f * 10.2], np.array([.36, .15, .10 + .06 * v, .15 * v, .11 * v ** 1.5, .05 * v ** 2]), np.array([.52, .47, .30, .14, .06, .025]) * k, 2.4 * min(1.3, k) + .1, r)
    n = int(.03 * SR); y[:n] += bp(r.standard_normal(n), 350, 2600) * np.exp(-tv(.03) / .005) * .10 * (.4 + v); y += modal([310, 640, 1150], [.05, .035, .02], [.035, .022, .012], len(y) / SR, r)[:len(y)]
    return pan2(fade(y, .0012, .1) * v, pan + (m - 78) * .012)
def glock(m, v=.6, pan=0.):
    f = float(hz(m)); r = seed('gl', m, v); y = modal([f, f * 1.0009, f * 2.756, f * 5.404, f * 8.93], np.array([.42, .14, .10 * v + .03, .05 * v, .02 * v]), np.array([1.0, .85, .22, .08, .03]) * (1046 / f) ** .4, 2.6, r)
    n = int(.012 * SR); y[:n] += bp(r.standard_normal(n), 1800, 7000) * np.exp(-tv(.012) / .002) * .05 * v; return pan2(fade(y, .0006, .2) * v, pan)
def xylo(m, v=.6, pan=0.):
    f = float(hz(m)); r = seed('xy', m, v); y = modal([f, f * 3.0, f * 6.1], [.5, .22 * v, .09 * v], np.array([.10, .035, .012]) * (523 / f) ** .5, .7, r)
    n = int(.01 * SR); y[:n] += bp(r.standard_normal(n), 900, 5000) * np.exp(-tv(.01) / .002) * .09 * v; return pan2(fade(y, .0005, .05) * v, pan)
def timp(m, v=.7, damp=1.):
    f = float(hz(m)); r = seed('ti', m, v); t = tv(1.9)
    y = modal(f * np.array([1, 1.504, 1.742, 2.0, 2.245, 2.494, 2.98]), np.array([.5, .30, .06, .16, .05, .08, .04]) * (np.array([1, .8, .7, .6, .6, .5, .4]) + .5 * v), np.array([.42, .5, .16, .4, .14, .3, .18]) * damp, 1.9, r)
    y += modal([f * .62], [.35], [.045], 1.9); n = int(.05 * SR); y[:n] += lp(r.standard_normal(n), 700) * np.exp(-tv(.05) / .010) * .35 * v; return pan2(fade(y, .0012, .2) * v * .9, .15)
def frame(v=.7, kind='dum', pan=-.1, r=None):
    r = r or seed('fr', v, kind); f = 92 * r.uniform(.98, 1.02) if kind == 'dum' else 235 * r.uniform(.97, 1.03); d = .55; t = tv(d); rat = np.array([1, 1.593, 2.136, 2.295, 2.653, 2.917, 3.5, 4.06])
    a = np.array([.8, .35, .22, .12, .12, .08, .06, .04]) if kind == 'dum' else np.array([.25, .4, .35, .3, .25, .2, .16, .12]); tau = (np.array([.16, .09, .06, .05, .045, .04, .03, .025]) if kind == 'dum' else np.array([.03, .04, .035, .03, .028, .024, .02, .016]))
    y = modal(f * rat * r.uniform(.99, 1.01, 8), a, tau, d, r); y += .4 * a[0] * np.sin(2 * np.pi * (f * t + 14 * .02 * (1 - np.exp(-t / .02)))) * np.exp(-t / .10)
    y += bp(r.standard_normal(len(t)), 250 if kind == 'dum' else 900, 2200 if kind == 'dum' else 6000) * np.exp(-t / (.007 if kind == 'dum' else .011)) * (.10 if kind == 'dum' else .22)
    return pan2(fade(y, .0008, .06) * v * .75, pan)
def shaker(v=.5, pan=.3, r=None, d=.075):
    r = r or seed('sh', v); t = tv(d); g = np.zeros(len(t)); k = r.integers(0, len(t) * 6 // 10, 90); g[k] = r.uniform(.3, 1, 90)
    y = bp(np.convolve(g, np.exp(-tv(.002) / .0004))[:len(t)] * r.standard_normal(len(t)), 3600, 11000) * np.minimum(t / .018, 1) * np.exp(-np.maximum(t - .02, 0) / .018); return pan2(fade(y, .002, .015) * v * .8, pan)
def tamb(v=.5, pan=.25, r=None, d=.32):
    r = r or seed('tb', v); out = np.zeros(int(d * SR + .5))
    for j in range(7):
        i = int(abs(r.normal(0, .008)) * SR); y = modal(r.uniform(4200, 11500, 5), r.uniform(.03, .1, 5), r.uniform(.02, .07, 5), d - .06, r); out[i:i + len(y)] += y[:len(out) - i]
    t = tv(d); out += modal([210, 340, 520], [.12, .1, .05], [.03, .025, .02], d)[:len(out)]; return pan2(fade(out, .0006, .05) * v * .8, pan)
def cymbal(d, env, seedv=0, bright=1.):
    """soft-mallet suspended cymbal, env(t) 0..1 opens it"""
    r = seed('cy', seedv); t = tv(d); e = env(t); nz = r.standard_normal((len(t), 2)); f = np.exp(r.uniform(math.log(300), math.log(9000), 90)); m = sum(np.sin(2 * np.pi * fk * t + r.uniform(0, 6)) * r.uniform(.4, 1) for fk in f[:60]) / 14
    lo = bp(nz, 250, 1400) * .5 + bp(m, 250, 2500)[:, None] * .5; hi = bp(nz, 3000, 11500) * .55 * bright + hp(m, 2500)[:, None] * .4
    return fade(lo * e[:, None] * .45 + hi * (e ** 2)[:, None] * .75, .004, .2)
def triangle(v=.5, pan=.35):
    r = seed('tri'); f = np.array([1287, 2571, 3480, 4702, 5903, 7411, 9120.]); return pan2(fade(modal(f, np.array([.05, .1, .12, .14, .1, .08, .05]), np.array([.7, .9, .8, .7, .5, .4, .25]), 2.0, r), .0006, .3) * v, pan)
def churchbell(f, v=.7, d=4.5):
    r = seed('cb', f); rat = [.5, 1, 1.002, 1.19, 1.5, 2, 2.004, 2.51, 2.66, 3.01, 4.17, 5.43]; a = [.22, .34, .12, .26, .12, .36, .12, .10, .09, .12, .07, .04]; tau = [2.6, 1.7, 1.7, 1.2, .9, .9, .85, .45, .4, .35, .22, .12]
    y = modal(np.array(rat) * f, a, tau, d, r); n = int(.03 * SR); y[:n] += bp(r.standard_normal(n), 700, 3500) * np.exp(-tv(.03) / .006) * .12; return fade(y, .0015, .6) * v

# ------------------------------------------------------------------ rooms
def room(dim, src, lis=(0, 0), rt=(1.5, 1.2, .7), seedv=0, tail=.5, pre=.012, er=1., air=9000):
    """stereo IR without the direct sound: (early reflections of this source, diffuse tail). dim = (w, l, h) m, src = (x, y) m seen from the listener"""
    n = int((max(rt) * 1.15 + .1) * SR); E = np.zeros((n, 2)); w, l, h = dim; sx, sy = src; lx, ly = w / 2 + lis[0], l * .3 + lis[1]; x0, y0, z0 = lx + sx, ly + sy, 1.4; r = seed('room', dim, seedv); d0 = math.hypot(sx, sy, .3)
    for i in range(-2, 3):
        for j in range(-2, 3):
            for k in range(-1, 2):
                if i == j == k == 0: continue
                X = (i * w + (x0 if i % 2 == 0 else w - x0)) - lx; Y = (j * l + (y0 if j % 2 == 0 else l - y0)) - ly; Z = (k * h + (z0 if k % 2 == 0 else h - z0)) - 1.8; D = math.sqrt(X * X + Y * Y + Z * Z); q = int((D - d0) / 343 * SR); b = abs(i) + abs(j) + abs(k)
                if 0 < q < n: a = d0 / D * .72 ** b * er * r.choice([1., 1., -1.]); p = X / D; E[q, 0] += a * math.sqrt(.5 - .42 * p); E[q, 1] += a * math.sqrt(.5 + .42 * p)
    E = lp(E, 5200, 1); t = np.arange(n) / SR; D = np.zeros((n, 2)); ed = [60, 250, 700, 1800, 4500, air]; rts = np.interp(np.arange(5), [0, 2, 4], rt); com = r.standard_normal(n); ind = r.standard_normal((n, 2))
    for b in range(5):
        c = [.95, .6, .3, .1, .05][b]; nz = bp(com[:, None] * c ** .5 + ind * (1 - c) ** .5, ed[b], ed[b + 1]); D += nz * np.exp(-6.91 * t / rts[b])[:, None] * [.9, 1, 1, 1, .75][b]
    D *= sstep(t, pre, pre + .035)[:, None]; D *= tail / np.sqrt((D ** 2).sum(0).mean()); return E, D
def conv(x, h): return fftconvolve(x, h, axes=0)[:len(x)]

# ------------------------------------------------------------------ measuring and mastering
def kweight(x):
    from scipy.signal import lfilter
    def shelf():
        G, Q, f = 3.999843853973347, .7071752369554196, 1681.974450955533; K = math.tan(math.pi * f / SR); Vh = 10 ** (G / 20); Vb = Vh ** .4996667741545416; a0 = 1 + K / Q + K * K
        return [(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0], [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0]
    def high():
        Q, f = .5003270373238773, 38.13547087602444; K = math.tan(math.pi * f / SR); a0 = 1 + K / Q + K * K; return [1, -2, 1], [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0]
    for b, a in (shelf(), high()): x = lfilter(b, a, x, axis=0)
    return x
def loud_blocks(x, win=.4, hop=.1):
    p = np.cumsum(np.r_[np.zeros((1, 2)), kweight(x) ** 2], 0); w, h = int(win * SR), int(hop * SR); i = np.arange(0, len(x) - w + 1, h); return (p[i + w] - p[i]).sum(1) / w
def lufs(x):
    z = loud_blocks(x); L = -.691 + 10 * np.log10(z + 1e-12); a = z[L > -70]; g = -.691 + 10 * np.log10(a.mean()) - 10; return -.691 + 10 * np.log10(z[(L > -70) & (L > g)].mean())
def truepeak(x):
    from scipy.signal import resample_poly
    return np.abs(resample_poly(x, 4, 1, axis=0)).reshape(len(x), -1).max(1)
def limiter(x, ceil_db, look=.004, rel=.09, tp=None):
    from scipy.ndimage import minimum_filter1d
    c = db(ceil_db); g = np.minimum(1, c / ((truepeak(x) if tp is None else tp) + 1e-12)); w = int(look * SR); g = minimum_filter1d(g, 2 * w + 1); g = _rel(g, math.exp(-1 / (rel * SR))); g = uniform_filter1d(g, w); return x * g[:, None], g
@njit(cache=True, nogil=True)
def _rel(g, a):
    y = np.empty(len(g)); s = 1.
    for i in range(len(g)):
        s = g[i] if g[i] < s else 1 - (1 - s) * a if 1 - (1 - s) * a < g[i] else g[i]; y[i] = s
    return y
