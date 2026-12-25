"""py -3.13 audio/build.py [-v] [-music] -> audio/film.wav (48 kHz, 24 bit, stereo, exactly DUR) and audio/stems/*.wav.
Times: src/timeline.js (through audio/tl.json) and audio/steps.json if it exists. Parts are rendered in 5 low-priority processes and kept in audio/cache until their code or their times change."""
import os, sys, time, hashlib, json, wave, inspect
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'): os.environ[k] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
LUFS, CEIL = -17., -1.5
# loudness of the music alone (LUFS, short-term) over seconds: it only ever goes up
from road import MUSIC
BUMP = [(39.1, 1.0, .5), (67.42, 2.4, .5), (70.8, .4, .5), (84.2, .6, .6)]        # seconds, dB, width: here the leveller lets a blow stand out
TARGET = [(t, l + .9) for t, l in MUSIC]                       # loudness of everything together: the leveller at the end keeps to this road
MUS, FX = ('tick', 'strings', 'organ', 'brass', 'choir'), ('water', 'metal', 'air', 'wave')
FADER = dict(tick=[(0, -8), (24, -7), (28, -2), (45, 1), (71, 1), (71.5, 1), (91, 0), (96, 2)], strings=[(0, -6), (26, -5), (32, -3), (96, -3)], organ=[(0, -4), (96, -4)], brass=[(0, -6), (28, -1), (96, -1)], choir=[(0, -10), (57, -8), (72, -8), (77, -8), (96, -8)], water=[(0, -2), (26, -4), (77, -4), (91, -5.5), (96, -5.5)], metal=[(0, -3), (26, -5), (77, -5), (91, -6), (96, -6)], air=[(0, -2), (26, -3), (80, -4), (96, -5)], wave=[(0, -5), (71, -5), (72, -4), (77, -4), (78, -5), (91, -5), (96, -4)])

def low():
    if os.name == 'nt': import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)
def raw(*n): return b''.join(open(os.path.join(HERE, x), 'rb').read() for x in n)
def job(a):
    kind, name = a; import tl; t0 = time.time(); lib = raw('synth.py', 'fast.py')
    if kind == 'mus':
        import score; s = inspect.getsource(score); f = score.PARTS[name]; cut = s[:s.index('# ------------------------------------------------------------------ organ: the registration')]
        blk = [b for b in s.split('# ------------------------------------------------------------------ ')[1:] if 'def %s(' % f.__name__ in b or (f.__name__ == '<lambda>' and 'def rank(' in b)]; key = (cut + ''.join(blk) + inspect.getsource(score.render) + name).encode() + lib + raw('organ.py', 'inst.py', 'space.py')
    else:
        import sfx; s = inspect.getsource(sfx); key = (s[:s.index('# ================')] + inspect.getsource(sfx.SCENES[name]) + name).encode() + json.dumps(tl.steps()).encode() + lib + raw('snd.py', 'ud_lib.py', 'fxlib.py')
    p = os.path.join(HERE, 'cache', '%s_%s_%s.npz' % (kind, name, hashlib.sha1(key + json.dumps(tl.J).encode()).hexdigest()[:14]))
    if os.path.exists(p): return a, p, 0.
    r = score.render(name) if kind == 'mus' else sfx.render(name); q = p[:-4] + '.%d.tmp.npz' % os.getpid(); np.savez(q, **{k: np.float32(v) for k, v in r.items()}); os.replace(q, p); return a, p, time.time() - t0
def write(p, x):
    r = np.random.default_rng(1); q = np.clip(np.round(x * 8388607 + r.uniform(-.5, .5, x.shape) + r.uniform(-.5, .5, x.shape)), -8388608, 8388607); q[x == 0] = 0; b = q.astype('<i4').reshape(-1, 1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(p, 'wb') as w: w.setnchannels(2); w.setsampwidth(3); w.setframerate(48000); w.writeframes(b)
def run(e, win, sr=48000, hop=960):
    """level (dB) of energy e in centred windows, one value per hop -> times, dB"""
    w = int(win * sr); c = np.cumsum(np.r_[0, e]); m = np.arange(0, len(e), hop); a = np.clip(m - w // 2, 0, len(e)); b = np.clip(m + w - w // 2, 0, len(e)); return m / sr, 10 * np.log10((c[b] - c[a]) / np.maximum(b - a, 1) + 1e-14)
def smooth(x, k): k = max(3, int(k) | 1); h = np.hanning(k + 2)[1:-1]; return np.convolve(np.pad(x, k // 2, 'edge'), h / h.sum(), 'valid')
def main():
    from concurrent.futures import ProcessPoolExecutor
    import tl, synth as Y, score, level; from synth import SR, db, sstep, hp, lp, bp; from tl import DUR, SHOTS, BLACK
    T0 = time.time(); low(); [os.makedirs(os.path.join(HERE, d), exist_ok=True) for d in ('cache', 'stems')]; N = int(round(DUR * SR)); tt = np.arange(N) / SR; v = '-v' in sys.argv; only = '-music' in sys.argv
    jobs = [('mus', n) for n in score.ORDER]
    if not only: import sfx; jobs = [('fx', n) for n in sfx.SCENES] + jobs
    with ProcessPoolExecutor(5, initializer=low) as ex: res = list(ex.map(job, jobs))
    print('parts %.0fs, new: %s' % (time.time() - T0, ' '.join('%s %.0f' % (a[1], s) for a, _, s in res if s)), flush=True); keep = {os.path.basename(p) for _, p, _ in res}
    st = {k: np.zeros((N, 2)) for k in MUS + FX}
    for (kind, name), p, _ in res:
        with np.load(p) as r:
            i = int(round(float(r['t0']) * SR)) if 't0' in r else 0
            for k in r:
                if k != 't0': x = r[k]; j = max(0, -i); m = min(len(x) - j, N - max(i, 0)); st[k][max(i, 0):max(i, 0) + m] += x[j:j + m]
    st['strings'] = hp(st['strings'], 34); st['choir'] = hp(st['choir'], 70)
    for k in st: st[k] *= db(np.interp(tt, *zip(*FADER[k])))[:, None]
    # ---- the long climb: the top is shut like a door, the weight stays. It opens again during the last second
    a, b = next((a, b) for n, a, b in SHOTS if n == 'climb'); m = (sstep(tt, a - .10, a + .30) * (1 - sstep(tt, b - 2.4, b + .05)))[:, None]
    for k in MUS + ('water', 'air'): st[k] = st[k] * np.sqrt(1 - m) + lp(st[k], 1500 if k == 'tick' else 820, 2) * np.sqrt(m)
    # ---- the music finds its road: slow gain (3 s) on the music without the clock
    E = lambda x: (Y.kweight(x) ** 2).sum(1)
    for _ in range(3):
        m = sum(st[k] for k in MUS if k != 'tick'); t, L = run(E(m), 1.6); g = smooth(np.interp(t, *zip(*MUSIC)) - (L - .691), 1.3 * 50); g = db(np.interp(tt, t, g))[:, None]
        for k in MUS:
            if k != 'tick': st[k] *= g
    if v: print('music gain %.1f..%.1f' % (20 * np.log10(g.min()), 20 * np.log10(g.max())))
    # under the full orchestra only the steel of the clock is left, its wooden body would just eat the headroom
    w = (sstep(tt, 27, 33) * (1 - sstep(tt, 90, 92)))[:, None]; st['tick'] -= lp(st['tick'], 900, 2) * w * .75
    # ---- the clock must be heard on every beat: each stroke is lifted (never lowered) until it stands 11 dB over everything else between 2 and 7 kHz
    bed = sum(st[k] for k in st if k != 'tick').mean(1); b2, k2 = bp(bed, 2000, 7000, 4) ** 2, bp(st['tick'].mean(1), 2000, 7000, 4) ** 2; kt, kg = [], []
    for k in range(77):
        i = int((k * tl.TICK + (0 if k else .03)) * SR)
        if k * tl.TICK > BLACK: break
        q = 10 * np.log10(k2[max(0, i - 240):i + 720].mean() / np.median([b2[max(0, i + o):max(0, i + o) + 960].mean() for o in range(-4000, 6000, 960)])); w = 14 if k < 26 else 11 if k < 57 or k >= 62 else 5; kt.append(k * tl.TICK); kg.append(np.clip(w - q, -6, 11))
    if v: print('clock lifted by ' + ' '.join('%.0f' % q for q in kg))
    st['tick'] *= db(np.interp(tt, np.r_[[[q - .3, q + .3] for q in kt]].ravel(), np.repeat(kg, 2)))[:, None]; st['tick'] = np.tanh(st['tick'] / .5) * .5
    # ---- leveller: 0.4 s loudness stays near TARGET. Peaks are pressed, valleys are lifted, both slowly enough not to pump
    end = 1 - sstep(tt, BLACK + .08, DUR - .002) ** .8; mix = sum(st.values()); G = np.zeros(N)
    for it in range(8):
        x = mix * db(G)[:, None]; t, L = run(E(x), .4); L -= .691; B = sum(h * np.exp(-((t - c) / w) ** 2) for c, h, w in BUMP); T = np.interp(t, *zip(*TARGET)) + B; d = L - T; lo = np.interp(t, [86, 91], [.9, .0]); c = np.where(d > 1.6, -(d - 1.6) * .6, np.where(d < -lo, -(d + lo) * .6, 0)); c[t > BLACK - .15] = c[np.searchsorted(t, BLACK - .15)]
        if it < 5: G += np.interp(tt, t, smooth(c, .42 * 50))
        if it > 1:                                             # the same for the plain level, where the low end counts fully: no blow may leave a hole behind it
            t, R = run((mix ** 2).mean(1) * db(G) ** 2, .4); i = np.arange(len(R)); hi = np.array([R[max(0, k - 500):k + 1].max() for k in i]); ah = np.array([np.percentile(R[k:k + 200], 30) for k in i]); before = np.maximum(ah, R * 0 + np.array([np.percentile(R[max(0, k - 200):k + 1], 40) for k in i])); up = np.maximum(0, hi - 2.8 - R); dn = np.maximum(0, R - before - 1.7 - .45 * B); c = up * .6 - np.where(up > 0, 0, dn) * .6; c[t > BLACK - .15] = c[np.searchsorted(t, BLACK - .15)]; G += np.interp(tt, t, smooth(c, .34 * 50))
    if v: print('leveller by shot: ' + ' '.join('%s %+.1f/%+.1f' % (n, G[int(a * SR):int(b * SR)].min(), G[int(a * SR):int(b * SR)].max()) for n, a, b in SHOTS))
    G = db(G) * end * sstep(tt, 0, .004)
    for k in st: st[k] *= G[:, None]
    mix = sum(st.values()); g = db(LUFS - Y.lufs(mix)); tp = Y.truepeak(mix)
    for _ in range(8):
        y, gr = Y.limiter(mix * g, CEIL, look=.005, rel=.14, tp=tp * g); d = LUFS - Y.lufs(y)
        if abs(d) < .01: break
        g *= db(d)
    pk = Y.truepeak(y).max(); s = min(1, db(CEIL) / pk); q = -20 * np.log10(np.maximum(gr, 1e-6)); print('LUFS %.2f  TP %.2f  master gain %+.1f dB  limiter dB by shot: ' % (Y.lufs(y * s), 20 * np.log10(pk * s), 20 * np.log10(g)) + ' '.join('%s %.1f' % (n, q[int(a * SR):int(b * SR)].max()) for n, a, b in SHOTS if q[int(a * SR):int(b * SR)].max() > .3))
    for k, x in st.items(): write(os.path.join(HERE, 'stems', k + '.wav'), x * g * s * gr[:, None])
    write(os.path.join(HERE, 'film.wav'), y * s); level.main()
    for f in os.listdir(os.path.join(HERE, 'cache')):
        if f not in keep and not only: os.remove(os.path.join(HERE, 'cache', f))
    print('total %.0fs' % (time.time() - T0))
if __name__ == '__main__': main()
