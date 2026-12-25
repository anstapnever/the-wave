"""py -3.13 audio/level.py [file.wav]: the rule of the level, by numbers. Windows of 0.4 s and 1 s, loudness (K-weighted) and plain RMS:
never more than 3 dB down within 1 s, never more than 4 dB under the maximum of the last 10 s. Free: only the last half tick (black). Prints OK or the exact bad seconds."""
import os, sys, wave
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np
from synth import kweight
from tl import DUR, BLACK
def rd(p):
    w = wave.open(p); assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (48000, 2, 3); b = np.frombuffer(w.readframes(w.getnframes()), np.uint8).reshape(-1, 3); x = np.zeros((len(b), 4), np.uint8); x[:, 1:] = b; return x.view('<i4').reshape(-1, 2) / 2 ** 31
def windows(e, w, hop=.02):
    n = int(w * 48000); c = np.cumsum(np.r_[0, e]); i = np.arange(0, len(e) - n + 1, int(hop * 48000)); return i / 48000, 10 * np.log10((c[i + n] - c[i]) / n + 1e-14)       # t = start of the window
def bad(t, L, w, last=BLACK):
    """windows that lie before the black"""
    ok = t + w <= last + 1e-6; t, L = t[ok], L[ok]; k1, k10 = 50, 500; fall = np.array([L[max(0, i - k1):i + 1].max() - L[i] for i in range(len(L))]); under = np.array([L[max(0, i - k10):i + 1].max() - L[i] for i in range(len(L))]); return t, fall, under
def spans(t, m):
    i = np.flatnonzero(m); return [] if not len(i) else [(t[a[0]], t[a[-1]]) for a in np.split(i, np.flatnonzero(np.diff(i) > 5) + 1)]
def main(p=os.path.join(H, 'film.wav')):
    x = rd(p); good = len(x) == round(DUR * 48000); print('samples %d %s' % (len(x), 'ok' if good else 'WRONG'))
    for name, e in (('loudness', (kweight(x) ** 2).sum(1) * 10 ** -.0691), ('rms', (x ** 2).mean(1))):
        for w in (.4, 1.):
            t, f, u = bad(*windows(e, w), w); a, b = spans(t, f > 3), spans(t, u > 4); good &= not a and not b
            print('  %-8s %.1f s: worst fall in 1 s %.2f dB at %.2f, worst under 10 s maximum %.2f dB at %.2f %s' % (name, w, f.max(), t[f.argmax()], u.max(), t[u.argmax()], '' if not a and not b else ' BAD fall ' + ' '.join('%.2f-%.2f' % q for q in a) + ' | under ' + ' '.join('%.2f-%.2f' % q for q in b)))
    print('LEVEL RULE: ' + ('OK' if good else 'BROKEN')); return good
if __name__ == '__main__': sys.exit(0 if main(*sys.argv[1:2]) else 1)
