"""A pipe organ, pipe by pipe, and a big wooden-iron clock. No samples.
pipe  = one flue or reed pipe: its own steady spectrum and a different spectrum while it starts to speak (2nd-4th partial first, then the fundamental), chiff, wind noise that follows the
        resonances of the tube, slow random drift, a common sag of the wind chest. Bass pipes speak slowly (.15 s), small ones in .02 s.
stop  = a rank of such pipes; a note is played on several ranks (16' 8' 4' 2 2/3' 2' mixture, reeds)."""
import numpy as np
from synth import SR, seed, hz, _wt, bp, lp, hp, slow, sstep, pan2, modal, fade, tv
from fast import _pipe, _knots, NZ
W0 = None
def wind(n0, n):
    """the wind chest: one curve for all pipes, so that the whole organ breathes together"""
    global W0
    if W0 is None: W0 = slow(110 * SR, seed('chest'), .45, 1.)
    return W0[n0:n0 + n]
N_ = np.arange(1, 61.)
def spec(fam, f):
    """steady spectrum, speaking spectrum: amplitude of partial 1..60"""
    n = N_; F = n * f; low = np.clip(np.log2(260 / f), 0, 3)                 # bass principals are cut narrower: richer
    if fam == 'flute': a = np.where(n == 1, 1., np.where(n % 2 == 1, .20 * (3 / n) ** 1.9, .045 * (2 / n) ** 1.5)); s = a * np.where(n == 1, .35, 1.) + np.where(n == 3, .5, 0) + np.where(n == 5, .16, 0)
    elif fam == 'prin': a = n ** -(1.42 - .20 * low) * np.exp(-F / 5200) * np.where(n == 2, 1.12, 1); s = a * np.where(n == 1, .3, np.where(n <= 4, 1.7, 1.))
    elif fam == 'string': a = n ** -(.80 - .06 * low) * np.exp(-F / 4300) * np.where(n == 1, .62, 1); s = a * np.where(n == 1, .3, np.where(n <= 5, 1.5, .8))
    else:                                                                    # reed: a beating tongue in a conical tube, strong up to its formant
        c = 620 if f < 130 else 1250; a = n ** -.42 / (1 + (F / c) ** 2.3) * (.75 + .5 / (1 + ((F - c * .8) / (c * .4)) ** 2)); s = a * n ** .25
    r = seed('pipe', fam, round(float(f), 1)); j = np.exp(r.normal(0, .16, len(n))); a = a * j; s = s * j; m = F < 13500; a = np.where(m, a, 0); s = np.where(m, s, 0)
    return a / np.sqrt((a ** 2).sum()), s / np.sqrt((s ** 2).sum()) * .9
_T = {}
def tables(fam, f):
    k = (fam, round(float(f), 1))
    if k not in _T:
        a, s = spec(fam, f); r = seed('ph', *k); ph = r.uniform(-.6, .6, len(a)) * (1 if fam != 'reed' else .25) + (0 if fam != 'reed' else 1) * N_ * .1; x = np.arange(4097) / 4096; B = np.sin(2 * np.pi * N_[:, None] * x + ph[:, None]); _T[k] = np.array([a @ B, s @ B])
    return _T[k]
def pipe(f, t0, d, fam='prin', v=1., key=0):
    """mono sound of one pipe, starts at t0 (seconds of the film, for the wind), key held d seconds"""
    r = seed('p', fam, round(float(f), 1), round(t0, 3), key); f = f * 2 ** (seed('tune', fam, round(float(f), 1)).normal(0, 1.8) / 1200); rise = np.clip(9 / f, .011, .19) * (.75 if fam == 'reed' else 1) * r.uniform(.85, 1.2); rel = np.clip(7 / f, .018, .16)
    n = int((d + rel * 6) * SR); w = wind(int(max(0, t0) * SR), n); L = {'prin': (.0085, .30), 'flute': (.013, .42), 'string': (.011, .22), 'reed': (.005, .10)}[fam]; y = np.zeros(n)
    _pipe(n, f, d, rise, rel, tables(fam, f), w, _knots(r, 2, n, .2), .2 * SR, NZ, int(r.integers(1 << 20)), L[0], 0., y)
    m = min(n, int(max(.05, rise * 3) * SR)); t = np.arange(m) / SR; c = min(f * 3.1, 7000); y[:m] += bp(r.standard_normal(m), max(120, c * .55), min(11000, c * 1.9), 1) * np.exp(-t / max(.007, rise * .55)) * (1 - np.exp(-t / .0015)) * L[1] * .55        # chiff
    k = min(n, 480); y[:38] *= np.linspace(0, 1, 38); y[-k:] *= np.linspace(1, 0, k); return y * v
# stop: ratio to the written 8' pitch, family, level dB, how much it falls towards the treble (dB per octave above C4)
STOP = dict(sub16=(.5, 'flute', 0., 0), prin16=(.5, 'prin', -2, 1), prin8=(1, 'prin', 0, 2), ged8=(1, 'flute', 0, 1.5), sal8=(1, 'string', -5, 2), oct4=(2, 'prin', -4, 3), fl4=(2, 'flute', -4, 3), quint=(3, 'prin', -10, 3.5), oct2=(4, 'prin', -10, 4), mix=(0, 'prin', -14, 3), bomb16=(.5, 'reed', -3, 1), trp8=(1, 'reed', -5, 3))
def note(buf, stop, m, t0, d, v=1., spread=1., key=0):
    """plays written note m (midi, 8' pitch) on one stop into a stereo buffer that starts at film time 0"""
    k, fam, g, tilt = STOP[stop]; rk = [k]
    if stop == 'mix':                                                        # a mixture repeats: every rank stays between 700 Hz and 4.2 kHz
        rk = []
        for q in (4, 6, 8, 12): f = float(hz(m)) * q; f = f / 2 if f > 4200 else f; f = f / 2 if f > 4200 else f; rk.append(f / float(hz(m)))
        rk = sorted(set(np.round(rk, 3)))
    for q in rk:
        f = float(hz(m)) * q
        if f < 24 or f > 7600: continue
        M = 69 + 12 * np.log2(f / 440); lv = 10 ** ((g - tilt * max(0, (M - 60) / 12)) / 20) * v; side = 1 if int(round(M)) % 2 else -1                                        # C and C sharp side of the case
        p = side * np.clip(.10 + (M - 30) * .011, .05, .75) * spread; tt = t0 + (seed('l', stop, m, round(t0, 3)).uniform(0, .012)); y = pipe(f, tt, d, fam, lv, key); i = int(tt * SR); j = max(0, -i); i = max(0, i); n = min(len(y) - j, len(buf) - i)
        if n > 0: buf[i:i + n] += pan2(y[j:j + n], p).astype(buf.dtype)

# ------------------------------------------------------------------ the clock
def tick(k, v=1., tock=False, small=False):
    """escapement of a big old clock heard from near: the pallet touches (12-20 ms before), the tooth drops on steel, the case and the iron rod answer. k gives every beat its own small differences"""
    r = seed('tick', k, tock, small); d = .42; q = (.93 if tock else 1.) * (1.35 if small else 1.) * r.uniform(.994, 1.006); y = np.zeros(int(d * SR + .5)); n = len(y); pre = r.uniform(.013, .019); j = lambda a, s=.12: np.asarray(a, float) * np.exp(r.normal(0, s, len(a)))
    steel = np.array([1985, 2760, 3420, 4310, 5230, 6680, 8150.]) * q; wood = np.array([312, 447, 688, 960, 1340.]) * q; rod = np.array([121, 196, 743, 1530.]) * q
    def hit(t0, a, soft):
        i = int(t0 * SR); m = n - i; w = modal(steel, j([.42, .62, .60, .50, .40, .22, .12]) * soft, [.0062, .0052, .0046, .0038, .0030, .0022, .0016], m / SR, r)[:m] + modal(wood, j([.62, .70, .46, .28, .17]), [.026, .021, .013, .009, .006], m / SR, r)[:m] + modal(rod, j([.50, .34, .030, .024]), [.030, .032, .085, .060], m / SR, r)[:m]
        c = bp(r.standard_normal(200), 1700, 7000, 1) * np.exp(-np.arange(200) / 26); w[:200] += c * 1.5 * soft; y[i:] += w * a
    hit(.002, .20 * r.uniform(.8, 1.2), .8); hit(.002 + pre, 1., 1.); hit(.002 + pre + r.uniform(.026, .031), .13, .7)
    y = fade(y, .0002, .1); y /= np.abs(y).max(); return y * v, .002 + pre
