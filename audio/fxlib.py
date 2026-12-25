"""Heavy sounds of this film: jets, shin-deep water, steel under load, paddle wheels, pressure. Every sound is built from what really happens, in order. Mono or stereo arrays, any level (sfx.py sets loudness)."""
import math
import numpy as np
from scipy.signal import fftconvolve
from synth import SR, tv, seed, bp, lp, hp, sstep, fade, nrm, pan2, slow, modal, db, pts, _wt
import ud_lib
from ud_lib import _bub, _reson, bubbles, crash, splash, thud, whoosh, clunk, rushing
from snd import plate, latch, hydra, steam, add, st, scrape, curve
_bubbles = bubbles
def bubbles(d, rate, rlo, rhi, r, skew=1.6, width=.6, xi=(.0, .035), pan=0., apow=.55):
    """a crowd, never a single singing 'bloop': pitch hardly rises, no bubble is much louder than its neighbours"""
    return _bubbles(d, rate * 1.0, rlo, rhi, r, skew, width, xi, pan, apow) * .62
ud_lib.bubbles = bubbles
def shape(d, r, *p, w=.5):
    """steady stereo noise with a drawn spectrum: (Hz, dB) points; w = how much the two channels share"""
    n = int(d * SR + .5); f = np.fft.rfftfreq(n, 1 / SR); g = 10 ** (np.interp(np.log2(np.maximum(f, 1)), [math.log2(a) for a, _ in p], [b for _, b in p]) / 20) * (f > 12) * np.minimum(1, (p[-1][0] / np.maximum(f, 1)) ** 2.6); c = r.standard_normal(n); out = np.stack([np.fft.irfft(np.fft.rfft(c * w ** .5 + r.standard_normal(n) * (1 - w) ** .5) * g, n) for _ in (0, 1)], 1); return out / out.std()
def turb(n, r, step, depth, lo=.1, hi=3.): return np.clip(np.exp(depth * slow(n, r, step, 1)), lo, hi)
def even(x, win=.35, k=.8):
    """takes the random swelling out of narrow low noise: it becomes a pressure, not a flutter"""
    e = np.sqrt(np.convolve(np.r_[(x ** 2).mean(-1) if x.ndim > 1 else x ** 2][::48], np.hanning(int(win * 1000)) / np.hanning(int(win * 1000)).sum(), 'same')) + 1e-6; e = np.interp(np.arange(len(x)), np.arange(len(e)) * 48, e); g = (e / np.median(e)) ** -k; return x * (g[:, None] if x.ndim > 1 else g)
# ------------------------------------------------------------------ air
def jet(d, r, env, refl=((0, .010), (1, .003)), bright=0., whine=.5):
    """a heavy landing engine: turbulence with a steep top, crackle (sharp pressure fronts), the echo from the water that slides through the spectrum as the height changes"""
    n = int(d * SR + .5); u = np.linspace(0, 1, n); x = shape(d, r, (20, -14), (45, -3), (95, 0), (220, -2), (520, -8 + bright), (1500, -17 + bright), (4000, -28 + bright * 1.5), (10000, -46 + bright * 1.5)); x = x * (turb(n, r, .035, .20) * turb(n, r, .21, .13))[:, None]
    q = np.maximum(0, x - 1.3) ** 1.6; x = x + hp(q, 300, 1) * .55; dl = np.interp(u, *zip(*refl)) * SR; i = np.arange(n); y = np.stack([x[:, c] - .52 * np.interp(i - dl, i, lp(x[:, c], 2600, 1), left=0) for c in (0, 1)], 1)
    f = 1180 * (1 + .16 * np.interp(u, np.linspace(0, 1, len(env)), env) / max(env)); w = _reson(r.standard_normal(n), f, .9985) + .7 * _reson(r.standard_normal(n), f * 1.52, .998); y += (nrm(w) * whine * .22)[:, None]
    return y * np.interp(u, np.linspace(0, 1, len(env)), env)[:, None]
def gale(d, r, env=(1, 1), howl=.35, lo=160, bright=0.):
    """wind on an edge: gusts, hollow resonances that wander, no whistle"""
    n = int(d * SR + .5); u = np.linspace(0, 1, n); g = turb(n, r, .55, .28) * turb(n, r, .13, .14); x = shape(d, r, (25, -4), (70, 0), (lo, 0), (500, -6 + bright), (1400, -14 + bright), (4000, -26 + bright * 1.3), (11000, -44 + bright * 1.6), w=.3) * g[:, None]
    for c in (0, 1):
        for f, a in ((235, 1.), (410, .6), (690, .28)): q = _reson(r.standard_normal(n), f * np.exp(.16 * slow(n, r, .5, 1)) * (.85 + .15 * g), .986); x[:, c] += q / q.std() * a * howl * g ** 1.6
    return x * np.interp(u, np.linspace(0, 1, len(env)), env)[:, None]
def hum(d, r, kind='cabin'):
    """ventilation, transformers at 100 Hz, a rack of fans; never a clean tone"""
    n = int(d * SR + .5); x = shape(d, r, (25, -12), (60, -2), (120, 0), (300, -5), (700, -13), (2000, -22), (5000, -34), (12000, -52), w=.6); ph = 2 * np.pi * np.cumsum(50 * (1 + .0006 * slow(n, r, .4, 1))) / SR
    y = sum(a * np.sin(k * ph + k * k) for k, a in ((2, .5), (4, .26), (6, .20), (8, .07), (12, .05))) * (1 + .10 * slow(n, r, .08, 1)); fan = sum(a * np.sin(2 * np.pi * np.cumsum(f * (1 + .003 * slow(n, r, .25, 1))) / SR + f) for f, a in ((87, .35), (174, .20), (261, .16), (522, .05))); return x + (y + fan)[:, None] * (.8 if kind == 'cabin' else .5)
def breath(r, inn=.85, out=1.05, hard=.5, gap=.10):
    """one breath inside a helmet: valve, air drawn over the teeth, turn, air out into the glass"""
    d = inn + gap + out + .1; n = int(d * SR + .5); t = np.arange(n) / SR; nz = r.standard_normal(n); e1 = sstep(t, 0, inn * .35) * (1 - sstep(t, inn * .72, inn)); u = t - inn - gap; e2 = sstep(u, 0, .07) * np.exp(-np.maximum(u - .10, 0) / (out * .34)) * (1 - sstep(u, out * .8, out)); j = turb(n, r, .02, .16)
    a = sum(g * (lambda q: q / q.std())(_reson(nz, np.full(n, f) * (1 + .10 * np.minimum(t / inn, 1)), R)) for f, R, g in ((560, .975, .5), (1240, .97, 1.), (2350, .955, .75), (3600, .93, .30))); b = sum(g * (lambda q: q / q.std())(_reson(nz, np.full(n, f) * (1 - .12 * np.clip(u / out, 0, 1)), R)) for f, R, g in ((210, .985, .8), (430, .98, 1.), (930, .97, .65), (1900, .95, .28)))
    y = (a * e1 * (.42 + .25 * hard) + b * e2 * (.75 + .4 * hard)) * j + shape(d, r, (60, 0), (200, -6), (900, -30), (2000, -60))[:n, 0] * e2 * .5
    for tt, g in ((.0, .5), (inn + gap - .015, .8)): c = modal([330, 610, 1150], [.6, .5, .25], [.010, .007, .004], .06, r) * g * 1.6; i = int(tt * SR); y[i:i + len(c)] += c[:n - i]
    return fade(lp(y, 5200, 1), .01, .05)
def alarm(d, r, on=.40, per=.625, m=(50, 51)):
    """a horn on the cabin wall: two reeds a half tone apart grind against each other, a tired membrane, a tin box"""
    n = int(d * SR + .5); t = np.arange(n) / SR; k = t % per; g = np.minimum(k / .012, 1) * np.where(k > on, np.exp(-(k - on) / .018), 1); y = 0
    for q in m: ph = np.cumsum(440 * 2 ** ((q - 69) / 12) * (1 - .06 * np.exp(-k / .02)) * (1 + .002 * slow(n, r, .05, 1))) / SR % 1; y = y + np.where(ph < .30, 1., -.43) + .5 * (2 * ph - 1)
    y = np.tanh(y * 1.4 + .15 * r.standard_normal(n)); y = bp(y, 190, 2300, 2); y = y + .9 * bp(y, 520, 760, 1) + .5 * bp(y, 1150, 1500, 1); return fade(y * g, .002, .02)
# ------------------------------------------------------------------ water
def wade(r, size=1., v=1., lift=True, deep=1.):
    """a leg in shin-deep water. 0 = the boot meets the surface: slap, the hole opens (low gulp), boot on gravel, the water it pushed away falls and closes, the leg is pulled out and drips"""
    d = 1.15; n = int(d * SR + .5); t = np.arange(n) / SR; q = r.uniform(.85, 1.18); z = lambda a, k, t0=0.: np.where(t >= t0, np.minimum(np.maximum(t - t0, 0) / a, 1) * np.exp(-np.maximum(t - t0 - a, 0) / k), 0.); y = np.zeros((n, 2)); nz = r.standard_normal((n, 2)); c = r.standard_normal(n)[:, None]; m = nz * .8 + c * .6
    y += bp(m, 260 / size ** .5, 2700, 1) * z(.0025, .020 * size ** .5)[:, None] * 1.0 * v
    f = (118 / size ** .6) * q * (1 + .55 * sstep(t, .02, .13)); y += (np.sin(2 * np.pi * np.cumsum(f) / SR) * z(.016, .055 * size ** .4) + 2.2 * lp(c[:, 0], 190 / size ** .4, 2) * z(.010, .07 * size ** .3))[:, None] * .85 * v * deep
    g = np.zeros(n); k = (r.uniform(.028, .10, 26) * SR).astype(int); g[k] = r.uniform(.2, 1, 26) * r.choice([-1, 1], 26); y += lp(fftconvolve(g, bp(r.standard_normal(500), 500, 2600, 1) * np.exp(-np.arange(500) / 90))[:n], 1700, 1)[:, None] * .55 * v                                       # gravel under the sole
    wash = turb(n, r, .012, .42) * z(.045, .13 * size ** .5, .015); y += bp(nz, 330, 3400 / size ** .3, 1) * (wash * .62 * v)[:, None]; y += bp(r.standard_normal((n, 2)), 1500, 6500, 1) * (turb(n, r, .005, .7) * z(.06, .10, .05) * .20 * v)[:, None]                                                                     # sheet of water, torn edge
    b = 230 * np.exp(-((t - .13) / .09) ** 2) + 60 * np.exp(-np.maximum(t - .2, 0) / .16) * (t > .2); y += bubbles(d, b, .0012, .0105 * size ** .5, r, 1.25, .35)[:n] * .62 * v
    if lift: a = r.uniform(.30, .40); u = t - a; e = np.where((u > 0) & (u < .26), np.sin(np.pi * np.clip(u / .26, 0, 1)) ** 1.5, 0); y += bp(r.standard_normal((n, 2)), 420, 2300, 1) * (e * turb(n, r, .015, .35) * .34 * v)[:, None] + bubbles(d, 330 * np.where(u > .12, np.exp(-np.maximum(u - .12, 0) / .15), 0), .0008, .0042, r, 1.1, .4)[:n] * .40 * v
    return fade(y, .0006, .15)
def machine_step(r, v=1., water=True):
    """a leg of steel, three hundred kilos on it: oil, joint, plate, ground, water"""
    y = np.zeros((int(1.35 * SR), 2)); add(y, wade(r, 2.1, 1.1, True, 1.2) if water else np.zeros((10, 2)), .10); add(y, thud(r, 52, .085, 1.5, 420), .10); x = plate(r, r.uniform(118, 140), .75, .060, .5, .35, .9); add(y, lp(x, 2300, 1), .104); add(y, lp(plate(r, r.uniform(250, 300), .32, .030), 2600, 1), .135)
    n = int(.24 * SR); h = lp(nrm(hydra(r, .24)), 1500, 1); add(y, h * .22, .0); add(y, steam(r, .16, 500, 3200, .01, .04) * .10, .24); return fade(y * v, .003, .2)
def pour_off(d, r, env, rate=520, big=.012):
    """water runs off a big wet thing: sheets, then ropes, then strings of drops"""
    n = int(d * SR + .5); e = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(env)), env); y = shape(d, r, (80, -16), (250, -4), (700, 0), (1800, -4), (4500, -13), (11000, -30), w=.25) * (e ** 1.3 * turb(n, r, .018, .22) * turb(n, r, .09, .2))[:, None] * .5; return fade(y + bubbles(d, rate * e + 2, .0010, big, r, 1.25)[:n] * 1.1, .01, .08)
def torrent(d, r, env, tone=1.):
    """tons of water in a small steel room: roar, thumping slugs, spray, boiling"""
    n = int(d * SR + .5); e = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(env)), env); slug = turb(n, r, .06, .42, .2, 2.6)
    y = shape(d, r, (30, -4), (80, 0), (240, -1), (700, -5), (1800, -10), (4200, -18), (9000, -30), (15000, -44), w=.4) * (e * (.55 + .45 * slug))[:, None] + even(shape(d, r, (25, -6), (50, 0), (90, -4), (150, -30), w=.9)) * (e * slug)[:, None] * .8
    y += shape(d, r, (300, -40), (900, -6), (2500, 0), (6000, -8), (12000, -24), w=.1) * (e ** 1.5 * turb(n, r, .009, .5) * .20 * tone)[:, None]; return np.tanh((y + bubbles(d, 900 * e + 1, .0014, .024, r, 1.2, .8)[:n] * 1.3) * .55)
def paddles(d, r, rate, amp, slip=None):
    """steel blades beat shallow water. rate = blades a second (curve), every blade: slap, thump, a sheet thrown backwards; the drive growls once per blade"""
    n = int(d * SR + .5); t = np.arange(n) / SR; u = np.linspace(0, 1, n); f = np.interp(u, np.linspace(0, 1, len(rate)), rate); a = np.interp(u, np.linspace(0, 1, len(amp)), amp); ph = np.cumsum(f * np.exp(.05 * slow(n, r, .09, 1))) / SR; hit = np.flatnonzero(np.diff(np.floor(ph)) > 0); B = []
    for k in range(10):
        q = seed('blade', k, int(r.integers(1 << 20))); m = int(.42 * SR); x = tv(.42); e = np.minimum(x / .003, 1) * np.exp(-x / .030); s = q.standard_normal((m, 2)) * .8 + q.standard_normal(m)[:, None] * .7
        z = bp(s, 170, 2100, 1) * e[:, None] * 1.0 + bp(q.standard_normal((m, 2)), 500, 4800, 1) * (np.minimum(x / .035, 1) * np.exp(-x / .085) * turb(m, q, .008, .5))[:, None] * .42 + (np.sin(2 * np.pi * (62 + 6 * q.normal()) * x * (1 + .5 * np.exp(-x / .02))) * np.minimum(x / .004, 1) * np.exp(-x / .055) * 1.5)[:, None] + bubbles(.42, 420 * np.exp(-((x - .06) / .05) ** 2), .0015, .013, q, 1.2, .5)[:m] * .55
        z[:int(.16 * SR)] += pan2(lp(plate(q, q.uniform(190, 330), .32, .022, .16, .3, .7), 1800, 1), 0)[:int(.16 * SR)]; B.append(fade(z, .0006, .12))
    y = np.zeros((n + SR // 2, 2))
    for k, i in enumerate(hit): z = B[(k * 7 + int(r.integers(3))) % 10]; y[i:i + len(z)] += z[:len(y) - i] * a[i] * r.uniform(.62, 1.1)
    p = 2 * np.pi * ph; g = sum(k ** -.75 * np.sin(k * p * 4 + k * k) for k in range(1, 22)); g = lp(g, 900, 1) * (1 + .3 * np.sin(p)); y[:n] += (nrm(g) * a * .42)[:, None] + shape(d, r, (60, -3), (180, 0), (600, -5), (1600, -10), (4500, -20), (12000, -40), w=.3) * (a * (.62 + .38 * np.sin(p + 1)))[:, None] * .22; return fade(y, .003, .1)
def sea_noise(d, r, chop=1.):
    """a very wide, very shallow sea: small waves break against each other everywhere, nothing near"""
    n = int(d * SR + .5); y = shape(d, r, (60, -14), (180, -5), (450, 0), (1100, -4), (2600, -11), (6000, -23), (12000, -40), w=.15); g = np.stack([turb(n, r, .33, .30) * turb(n, r, .07, .16) for _ in (0, 1)], 1); return y * g * .7 + bubbles(d, np.clip(46 * chop * np.exp(.6 * slow(n, r, .4, 1)), 5, 200), .0018, .012, r, .95, .8)[:n] * 1.1
# ------------------------------------------------------------------ steel
def big_plate(r, f=62, d=1.8, tau=.34, k=34, hi=2600, soft=900):
    """a large steel structure is hit: dense, unevenly spaced modes, the high ones die first"""
    fr = np.sort(np.exp(r.uniform(math.log(f), math.log(hi), k))); fr[:3] = [f, f * 1.52, f * 2.27]; a = r.uniform(.35, 1, k) / (1 + (fr / soft) ** 1.4); ta = tau * (150 / np.maximum(fr, 90)) ** .55 * r.uniform(.6, 1.2, k); y = modal(fr, a, ta, d, r); m = int(.02 * SR); y[:m] += bp(r.standard_normal(m), 250, 3800, 1) * np.exp(-tv(.02) / .004) * 1.6; return fade(nrm(y), .0006, d * .3)
def groan(r, d, f=(38, 52, 44), body=(58, 91, 137, 188, 263, 372, 540, 820), rough=.5, tau=.10, e=(0, 1, .8, 1, 0)):
    """steel under load: two edges stick and slip; the slip rate wanders, a big hollow body answers"""
    n = int(d * SR + .5); u = np.linspace(0, 1, n); F = np.interp(u, np.linspace(0, 1, len(f)), f) * np.exp(rough * .10 * slow(n, r, .06, 1) + .05 * slow(n, r, .3, 1)); ph = np.cumsum(F) / SR; k = np.flatnonzero(np.diff(np.floor(ph)) > 0); x = np.zeros(n); x[k] = np.exp(rough * r.normal(0, .8, len(k))); saw = 2 * (ph % 1) - 1
    x = np.convolve(x, np.hanning(40))[:n] + .10 * lp(saw, 700, 1); b = np.asarray(body, float) * np.exp(r.uniform(-.22, .22)) * r.uniform(.93, 1.07, len(body)); h = modal(b, .9 / (1 + (b / 260) ** 1.7), tau * (100 / b) ** .7, .7, r); y = fftconvolve(x, h)[:n]; E = np.interp(u, np.linspace(0, 1, len(e)), e) * np.clip(1 + .35 * slow(n, r, .12, 1), .2, 2)
    y = y / y.std(); y += .16 * bp(r.standard_normal(n), 200, 1600, 1) * np.clip(np.abs(lp(y, 30, 1)), 0, 2); return fade(y * E, .02, .06)
def tear(r, d):
    """a rib that has lain in gravel for years comes loose: groan, shriek kept low, cracks, rattling plates"""
    y = np.zeros((int(d * SR + .5), 2)); add(y, pan2(groan(r, d, (30, 58, 46, 88, 60), (74, 118, 171, 243, 365, 520, 790, 1180), .9, .07), -.1), 0, .8); add(y, pan2(groan(r, d * .8, (96, 142, 120, 180), (210, 340, 515, 760, 1130, 1650), 1.1, .03), .2), d * .12, .34); q = np.sort(r.uniform(.05, d - .25, 9))
    for i, a in enumerate(q): add(y, pan2(lp(plate(r, r.uniform(150, 420), r.uniform(.4, 1.), .035, .3, .8, .8), 3000, 1), r.uniform(-.4, .4)), a, 1.6)
    return y
def cable(r):
    """a steel cable parts: crack, the end whips past, slaps the frame"""
    d = .7; n = int(d * SR + .5); t = np.arange(n) / SR; y = np.zeros((n, 2)); y += (bp(r.standard_normal(n), 350, 7500, 1) * np.exp(-t / .0035) * 2.6 + bp(r.standard_normal(n), 120, 900, 1) * np.exp(-t / .022) * 2.0)[:, None]; add(y, pan2(plate(r, 260, .8, .030, .4, 1., 1.), 0), .001); add(y, whoosh(r, .20, .35, (900, 2600, 700), 1.1, .7), .012, .55); add(y, pan2(lp(plate(r, 340, .9, .028, .3, 1.2, .6), 4500, 1), .5), .155, .9); add(y, pan2(plate(r, 290, .5, .022, .3, .8, .6), .3), .235, .7); return fade(y, .0004, .1)
def ratchet(r, d, n=9, f=210):
    y = np.zeros((int((d + .5) * SR), 2))
    for k in range(n): u = k / (n - 1); add(y, pan2(lp(plate(r, f * r.uniform(.95, 1.05), .5 + .4 * u, .03, .3, .9, .9), 2800, 1), 0), d * (u ** 1.25), 1); add(y, thud(r, 88, .035, .7, 500), d * (u ** 1.25), 1)
    return y
def slam(r, f=54, v=1.):
    """a hatch of half a ton falls into its seat"""
    y = np.zeros((int(2.2 * SR), 2)); add(y, pan2(big_plate(r, f, 2., .30), 0), 0); add(y, clunk(r), .002, .9); add(y, thud(r, 41, .16, 1.6, 260), 0, 1.3); add(y, pan2(lp(plate(r, 170, .7, .05, .5, .7, .8), 2400, 1), .2), .058, .6); return fade(y * v, .0008, .5)
def seaimpact(r, d, hits, size=1.):
    """tons of water: crash() of the library with a deeper floor and without its hiss"""
    y = crash(r, hits, d)[:int(d * SR)]; y = lp(y, 5200, 1) + .35 * lp(y, 900, 1); t = np.arange(len(y)) / SR; h = hits[0][0]; f = 46 / size ** .4 * (1 + .9 * np.exp(-np.maximum(t - h, 0) / .06)); s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.where(t >= h, np.minimum((t - h) / .008, 1) * np.exp(-np.maximum(t - h, 0) / (.42 * size)), 0); return y + s[:, None] * .75
