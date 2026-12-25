"""Synthesised spaces: stereo impulse responses (early reflections + band-wise decaying tail)."""
import math
import numpy as np
from synth import SR, seed, lp, bp, sstep
def hall(rt=(6.2, 5.0, 2.0), size=1., seedv=5, pre=.022, tail=1., er=.55, air=8500):
    """stereo in, stereo out: (IR for left input, IR for right input), each stereo. Early reflections of a stone nave, then a dense tail, low end lives longest"""
    n = int(min(max(rt), 6.) * 1.02 * SR); t = np.arange(n) / SR; ed = [38, 110, 250, 600, 1400, 3200, air]; rts = np.interp(np.arange(6), [0, 2.5, 5], rt); lev = np.array([.55, .8, 1., 1., .8, .5]); H = []
    for ch in (0, 1):
        r = seed('hall', seedv, ch); cm = seed('hallc', seedv).standard_normal(n); E = np.zeros((n, 2)); D = np.zeros((n, 2)); T = pre
        for k in range(34):
            T += r.exponential(.0052 * size) + .0011 * size; i = int(T * SR); a = er * .82 ** (k * .55) * r.choice([1., -1.]) * r.uniform(.6, 1.); p = r.uniform(-1, 1) * .9 + (-.25 if ch == 0 else .25); p = np.clip(p, -1, 1)
            if i < n: E[i, 0] += a * math.cos((p + 1) * math.pi / 4); E[i, 1] += a * math.sin((p + 1) * math.pi / 4)
        E = lp(E, 4200, 1); nz = r.standard_normal((n, 2))
        for b in range(6): c = [.85, .5, .2, .08, .04, .02][b]; D += bp(cm[:, None] * c ** .5 + nz * (1 - c) ** .5, ed[b], ed[b + 1], 2) * (np.exp(-6.91 * t / rts[b]) * lev[b])[:, None]
        D *= (sstep(t, pre, pre + .09 * size) * (1 - sstep(t, t[-1] - .4, t[-1])))[:, None]; D *= tail / np.sqrt((D ** 2).sum(0).mean()); D[:, ch] *= 1.12; H.append(E + D)
    return H
def convolve(x, H):
    from scipy.signal import fftconvolve
    return (fftconvolve(x[:, :1], H[0], axes=0) + fftconvolve(x[:, 1:], H[1], axes=0))[:len(x)] * .707
