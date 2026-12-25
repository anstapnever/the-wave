"""Compiled voices: one organ pipe, one string player / horn / singer. Everything (drift, vibrato, tremolo, bow and wind noise, speaking spectrum) runs sample by sample in one loop."""
import math
import numpy as np
from numba import njit
from scipy.signal import fftconvolve
import synth as Y
from synth import SR, seed, hz, pan2, fade, tables, body
@njit(cache=True, fastmath=True, nogil=True)
def _pipe(n, f, d, rise, rel, tab, w, kn, kstep, nz, nzo, ln, noise, out):
    """tab[0] steady, tab[1] speaking; w wind chest; kn 2 rows of slow random knots"""
    M = tab.shape[1] - 1; ph = 0.; D = int(d * 48000); a1 = 0.; b1 = 0.; a2 = 0.; b2 = 0.; R1 = .9975; R2 = .995; c1 = 2 * R1 * math.cos(2 * math.pi * f / 48000); f2 = min(f * 2.02, 9000.); c2 = 2 * R2 * math.cos(2 * math.pi * f2 / 48000)
    ka = math.exp(-1.6 / (rise * 48000)); ks = math.exp(-1. / (rise * 1.15 * 48000)); kp = math.exp(-1. / (rise * .8 * 48000)); kr = math.exp(-1. / (rel * 48000)); ea = 1.; es = 1.; ep = 1.; er = 1.; LN = len(nz) - 1
    for i in range(n):
        x = i / kstep; j = int(x); u = x - j; dr = kn[0, j] * (1 - u) + kn[0, j + 1] * u; am = kn[1, j] * (1 - u) + kn[1, j + 1] * u; wi = w[i] if i < len(w) else 0.
        ea *= ka; es *= ks; ep *= kp
        if i > D: er *= kr
        F = f * (1 + .00055 * wi + .00035 * dr - .006 * ep - .004 * (1 - er)); ph += F / 48000.; ph -= math.floor(ph); x = ph * M; j = int(x); u = x - j
        s0 = tab[0, j] * (1 - u) + tab[0, j + 1] * u; s1 = tab[1, j] * (1 - u) + tab[1, j + 1] * u; e = (1 - ea) * er
        q = nz[(i + nzo) & LN]; y1 = q * (1 - R1) + c1 * a1 - R1 * R1 * b1; b1 = a1; a1 = y1; y2 = q * (1 - R2) + c2 * a2 - R2 * R2 * b2; b2 = a2; a2 = y2
        out[i] = (s0 * (1 - es) + s1 * es) * e * (1 + .022 * wi + .02 * am) + (y1 * 7 + y2 * 3.5) * ln * e
@njit(cache=True, fastmath=True, nogil=True)
def _desk(n, f, t_on, d, at, rel, vib, vr, vl, vh, det, trem, tab, br0, br1, nl, n1, n2, kn, kstep, nz, nzo, dyn, vel, gl, out):
    """one player, one note. kn rows: pitch drift, loudness, vibrato rate, tremolo speed, tremolo depth"""
    L, M = tab.shape[0], tab.shape[1] - 1; ph = 0.; vp = kn[2, 0] * 6; tp = kn[3, 0] * 3; LN = len(nz) - 1; a = 0.; b = 0.; g1 = 1 - math.exp(-2 * math.pi * n2 / 48000); g2 = 1 - math.exp(-2 * math.pi * n1 / 48000); on = int(t_on * 48000); D = on + int(d * 48000)
    for i in range(n):
        if i < on: out[i] = 0.; continue
        x = i / kstep; j = int(x); u = x - j; w = 1 - u; t = (i - on) / 48000.
        x = min(1., t / at); e = x * x * (3 - 2 * x); q = min(1., t / d); e *= .84 + .20 * math.sin(math.pi * q ** .75)
        if i > D: e *= math.exp(-(i - D) / (rel * 48000.))
        vd = (t - vl) / vh; vd = 0. if vd < 0 else 1. if vd > 1 else vd; vp += 2 * math.pi * vr * (1 + .05 * (kn[2, j] * w + kn[2, j + 1] * u)) / 48000.
        if trem > 0:
            tp += math.pi * (6.4 + .6 * (kn[3, j] * w + kn[3, j + 1] * u)) * 2 / 48000.; e *= (1 - trem) + trem * abs(math.sin(tp * .5)) ** .6
            vd *= .25
        sv = math.sin(vp); c = det + 2.4 * (kn[0, j] * w + kn[0, j + 1] * u) + vib * vd * sv - gl * math.exp(-t / .035); ph += f * 2 ** (c / 1200.) / 48000.; ph -= math.floor(ph)
        dy = dyn[i]; e *= vel * dy; bb = (br0 + br1 * min(1.2, e)) * (1 + .08 * vd * sv) + .3 * math.exp(-t / .02) * vel; bb = 0. if bb < 0 else min(bb, L - 1.0001); k = int(bb); h = bb - k; x = ph * M; m = int(x); v = x - m
        s = (1 - h) * (tab[k, m] * (1 - v) + tab[k, m + 1] * v) + h * (tab[k + 1, m] * (1 - v) + tab[k + 1, m + 1] * v); q = nz[(i + nzo) & LN]; a += g1 * (q - a); b += g2 * (a - b)
        out[i] = s * e * (1 + .05 * (kn[1, j] * w + kn[1, j + 1] * u)) + (a - b) * nl * (e + .02 * vel * dy * math.exp(-t / .02))
NZ = seed('table').standard_normal(1 << 20)
def _knots(r, k, n, step): return r.normal(0, 1, (k, int(n / (step * SR)) + 3))
def desk(inst, t0, d, m, vel, players, width, pan, dyn, art='', key=0):
    """like synth.phrase for ONE long note, compiled. -> (start, stereo)"""
    I = Y.INST[inst]; f = float(hz(m)); tab = tables(I['sp'], f * 1.15); n = int((d + I['rel'] * 3 + .2) * SR); a = t0 - .06; dy = np.broadcast_to(np.asarray(dyn(np.arange(n) / SR + a), float), (n,)).copy(); ng = 1 if players == 1 or I['body'] is None else 3; G = [np.zeros((n, 2)) for _ in range(ng)]; y = np.zeros(n)
    for p in range(players):
        r = seed(inst, key, p, round(t0, 3), m); at = min(I['att'] * (1.35 - .6 * vel) * r.uniform(.85, 1.15) * 1.6, d * .45); lo, hi = I['nb']
        _desk(n, f, max(0, .06 + r.normal(0, I['ts'])), d, at, I['rel'] * .42, I['vib'] * r.uniform(.8, 1.2), I['rate'] * r.uniform(.94, 1.06), min(I['late'], d * .28) * r.uniform(.8, 1.3), min(.5, d * .4), r.normal(0, I['det']) * (1 if players > 1 else .3), .72 if 't' in art else 0., tab, I['br'][0], I['br'][1], I['nz'] * 1.9, lo, hi, _knots(r, 5, n, .22), .22 * SR, NZ, int(r.integers(1 << 20)), dy, vel, 28. if inst in ('horn', 'tbn') else 0., y)
        G[p % ng] += pan2(y / math.sqrt(players), pan + (width * ((p + .5) / players * 2 - 1) + r.normal(0, .04) if players > 1 else 0))
    out = 0
    for g, x in enumerate(G): out = out + (fftconvolve(x, body(I['body'], g)[:, None], axes=0)[:n] if I['body'] else x)
    return a, fade(out, .004, .03)
