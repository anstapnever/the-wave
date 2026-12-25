"""Extra instruments for the film on top of synth.py: choir, low brass, trumpet, glass, music box, big drums, low gong."""
import numpy as np
import synth as Y
from synth import SR, tv, seed, bp, lp, hp, hz, modal, fade, pan2, slow, sstep, _res

def sp_oo(n, f, b): return n ** -.75 * (.05 + _res(f, (310, 110, 1.), (720, 130, .35 + .3 * b), (2500, 300, .03 + .05 * b))) * np.exp(-f / 5000)
def sp_ah(n, f, b): return n ** -.45 * (.05 + _res(f, (640, 150, 1.), (1080, 170, .6), (2650, 260, .10 + .16 * b), (3300, 300, .08 + .1 * b))) * np.exp(-f / 5000)
def sp_tbn(n, f, b): return n ** -.22 * np.exp(-(f / (430 + 2100 * b)) ** 1.15) * (.42 + _res(f, (520, 260, .9), (1500, 500, .35)))
def sp_tpt(n, f, b): return n ** -.15 * np.exp(-(f / (900 + 3000 * b)) ** 1.2) * (.4 + _res(f, (1150, 420, .9), (2500, 700, .4)))
def sp_oca(n, f, b): return np.where(n == 1, 1., np.where(n == 2, .10 + .1 * b, np.where(n == 3, .13, .25 * n ** -2.))) * np.exp(-f / 4200)
Y.INST.update(
    oo=dict(sp=sp_oo, att=.28, rel=.55, vib=17, rate=5.2, late=.4, det=12, nz=.05, nb=(500, 2600), br=(.2, 1.6), gl=.09, body=None, ts=.035),
    ah=dict(sp=sp_ah, att=.10, rel=.45, vib=22, rate=5.4, late=.3, det=13, nz=.05, nb=(700, 3600), br=(.3, 2.0), gl=.06, body=None, ts=.02),
    tbn=dict(sp=sp_tbn, att=.035, rel=.12, vib=3, rate=4.8, late=.5, det=5, nz=.012, nb=(300, 2200), br=(.15, 2.7), gl=.022, body=None, ts=.005),
    tpt=dict(sp=sp_tpt, att=.026, rel=.10, vib=7, rate=5.3, late=.35, det=4, nz=.012, nb=(900, 4500), br=(.15, 2.4), gl=.016, body=None, ts=.004),
    oca=dict(sp=sp_oca, att=.030, rel=.07, vib=9, rate=5.0, late=.25, det=1, nz=.055, nb=(900, 3600), br=(.4, 2.), gl=.014, body=None, ts=.002))

def mbox(m, v=.7, pan=0., warm=1.):
    """music box: a steel tooth on a small wooden box"""
    f = float(hz(m)); r = seed('mb', m, round(v, 3)); k = (880 / f) ** .55; y = modal([f, f * 1.0011, f * 2.0, f * 3.01, f * 6.27], np.array([.50, .12, .09, .05, .11 * v]), np.array([.75, .62, .30, .16, .035]) * k, min(3., 3.6 * k), r)
    n = int(.03 * SR); y[:n] += bp(r.standard_normal(n), 700, 4200, 1) * np.exp(-tv(.03) / .0028) * .10 * (.4 + v); b = modal([265, 430, 790, 1320], np.array([.10, .09, .06, .03]) * warm, [.03, .024, .015, .009], .25, r); y[:len(b)] += b[:len(y)]
    return pan2(fade(y, .0007, .15) * v, pan)
def glass(m, d, v=.6, pan=0.):
    """wet fingers on the rims of glasses"""
    f = float(hz(m)); r = seed('gls', m, round(d, 3)); n = int((d + 1.1) * SR); t = np.arange(n) / SR; e = sstep(t, 0, .13) * np.where(t > d, np.exp(-(t - d) / .32), 1) * (1 + .10 * np.sin(2 * np.pi * 4.6 * t + 1) * sstep(t, .2, .6)); out = np.zeros((n, 2))
    for q, (c, p) in enumerate(((-3, -.35), (0, 0), (4, .35))):
        ph = 2 * np.pi * np.cumsum(f * 2 ** (c / 1200) * (1 + .0007 * slow(n, r, .2, 1))) / SR + q; y = np.sin(ph) + .13 * np.sin(2 * ph + 1) * e + .045 * np.sin(3 * ph) + .02 * np.sin(4.02 * ph); y = y + bp(r.standard_normal(n), f * .92, f * 1.09) * .5; out += pan2(y * e, pan + p) * .33
    return fade(out, .003, .1) * v
def taiko(v=.9, f=68., pan=0., r=None):
    r = r or seed('tk', round(v, 3), f); d = 1.5; t = tv(d); y = np.sin(2 * np.pi * np.cumsum(f * (1 + .75 * np.exp(-t / .018))) / SR) * np.exp(-t / .24) * .9 + modal(f * np.array([1.59, 2.14, 2.65, 3.5, 4.6]) * r.uniform(.99, 1.01, 5), [.42, .30, .22, .16, .1], [.13, .10, .08, .05, .03], d, r)
    y += lp(r.standard_normal(len(t)), 1500 + 1500 * v, 1) * np.exp(-t / .010) * .75 * v + bp(r.standard_normal(len(t)), 1500, 5000, 1) * np.exp(-t / .004) * .25 * v; return pan2(fade(np.tanh(y * 1.2), .0008, .3) * v, pan)
def rim(v=.6, pan=.2, r=None):
    r = r or seed('rim', round(v, 3)); y = modal(np.array([410, 760, 1180, 1890]) * r.uniform(.98, 1.02, 4), [.5, .45, .3, .15], [.022, .017, .012, .007], .2, r); y[:120] += bp(r.standard_normal(120), 900, 5000, 1) * np.exp(-np.arange(120) / 30) * .3; return pan2(fade(y, .0005, .04) * v, pan)
def gong(v=.7, d=3.2):
    r = seed('gong'); f = np.array([58, 87, 116, 163, 219, 287, 371, 468, 610, 790, 1010.]); t = tv(d); y = modal(f, np.array([1, .8, .7, .6, .5, .45, .35, .28, .2, .14, .1]), [1.1, 1., .95, .9, .8, .7, .55, .45, .35, .25, .18], d, r) * (1 - .55 * np.exp(-t / .05)); return pan2(fade(y, .004, .6) * v * .5, 0)
