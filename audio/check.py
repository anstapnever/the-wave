"""py -3.13 audio/check.py tag [a b [stem...]]   numbers per shot, bands as in REFERENCE.md, pictures tmp/snd_<tag>_*.png; with a b: a close look at that stretch"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '2'; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, synth as Y; from synth import SR; from tl import EV, SHOTS, DUR, TICK, BLACK; from level import rd, windows
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = os.path.join(H, '..', 'tmp'); tag = sys.argv[1] if len(sys.argv) > 1 else 'a'; NM = ('tick', 'strings', 'organ', 'brass', 'choir', 'water', 'metal', 'air', 'wave')
def spec(ax, x, a, b, fmax=14000, nf=4096, lo=-135, hi=-40):
    y = x[int(a * SR):int(b * SR)].sum(1) / 2; ax.specgram(y + 1e-9 * np.random.default_rng(0).normal(size=len(y)), NFFT=nf, Fs=SR, noverlap=nf * 3 // 4, cmap='magma', vmin=lo, vmax=hi, xextent=(a, b)); ax.set_yscale('symlog', linthresh=200, linscale=.5); ax.set_ylim(20, fmax); k = [30, 60, 100, 200, 400, 800, 1600, 3200, 6400, 12800]; ax.set_yticks(k); ax.set_yticklabels(k, fontsize=7); ax.minorticks_off()
def cuts(ax, a, b, c='c'):
    for n, t, _ in SHOTS:
        if a - 1e-6 <= t < b: ax.axvline(t, color=c, lw=.6, alpha=.7); ax.text(t, ax.get_ylim()[1], n, fontsize=7, va='bottom')
mix = rd(os.path.join(H, 'film.wav'))
if len(sys.argv) > 3:
    a, b = map(float, sys.argv[2:4]); ns = sys.argv[4:] or ['mix']; fig, ax = plt.subplots(len(ns), 1, figsize=(22, 6.5 * len(ns)), squeeze=False)
    for q, n in zip(ax[:, 0], ns): spec(q, mix if n == 'mix' else sum(rd(os.path.join(H, 'stems/%s.wav' % k)) for k in n.split('+')), a, b, 12000, 2048, -130, -45); q.set_ylabel(n); cuts(q, a, b); q.set_xticks(np.arange(np.ceil(a / TICK) * TICK, b, TICK)); [q.axvline(v, color='lime', lw=.5, alpha=.6) for v in EV.values() if a < v < b]
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'snd_%s_zoom.png' % tag), dpi=62); sys.exit()
X = {n: rd(os.path.join(H, 'stems/%s.wav' % n)) for n in NM}; X['mix'] = mix; L = lambda x: 10 * np.log10(np.maximum((x ** 2).mean(), 1e-14)); K = {n: (Y.kweight(x) ** 2).sum(1) for n, x in X.items()}; lu = lambda e: -.691 + 10 * np.log10(e.mean() + 1e-14)
print('LUFS %.2f  TP %.2f dBTP  DC %.1e  L-R %+.2f dB  corr %.2f  mono loss %.2f dB  stem sum error %.1e' % (Y.lufs(mix), 20 * np.log10(Y.truepeak(mix).max()), np.abs(mix.mean(0)).max(), L(mix[:, 0]) - L(mix[:, 1]), np.corrcoef(mix.T)[0, 1], L(mix.mean(1)) - (L(mix[:, 0]) + L(mix[:, 1])) / 2, np.abs(sum(X[n] for n in NM) - mix).max()))
bands = [(30, 60), (60, 120), (120, 240), (240, 480), (480, 1000), (1000, 2000), (2000, 5000), (5000, 14000)]
def bal(y): F = (np.abs(np.fft.rfft(y.mean(1) * np.hanning(len(y)))) ** 2); f = np.fft.rfftfreq(len(y), 1 / SR); s = 2 / (len(y) ** 2 * .375); return [10 * np.log10(F[(f >= a) & (f < b)].sum() * s + 1e-12) for a, b in bands]
print('%-7s  LUFS maxM  rms crest | ' % 'shot' + ' '.join('%5s' % n[:5] for n in NM) + ' | corr mono | level (dBFS rms) in ' + ' '.join('%d-%d' % b for b in bands))
for n, a, b in SHOTS:
    i = slice(int(a * SR), int(b * SR)); y = mix[i]; e = K['mix'][i]; w = int(.4 * SR); cs = np.cumsum(np.r_[0, e]); mm = -.691 + 10 * np.log10(((cs[w:] - cs[:-w]) / w).max() + 1e-14); print('%-7s %5.1f %5.1f %5.1f %4.1f | ' % (n, lu(e), mm, L(y), 20 * np.log10(np.abs(y).max()) - L(y)) + ' '.join('%5.0f' % max(-99, lu(K[k][i])) for k in NM) + ' | %4.2f %4.1f | ' % (np.corrcoef(y.T)[0, 1], L(y.mean(1)) - (L(y[:, 0]) + L(y[:, 1])) / 2) + ' '.join('%5.1f' % q for q in bal(y)))
t, l = windows(K['mix'], 1.); print('loudness per 5 s: ' + '  '.join('%d:%.1f' % (a, 10 * np.log10(np.mean(10 ** (l[(t >= a) & (t < min(a + 5, BLACK - 1))] / 10))) - .691) for a in range(0, 95, 5)))
print('fx minus music, dB: ' + ' '.join('%s %+.0f' % (n, lu(sum((Y.kweight(X[k][int(a * SR):int(b * SR)]) ** 2).sum(1) for k in NM[5:])) - lu(sum(K[k][int(a * SR):int(b * SR)] for k in NM[:5]))) for n, a, b in SHOTS))
for n, x in X.items():
    d = np.abs(np.diff(x, 2, axis=0)).max(1); loc = Y.uniform_filter1d(d, 960) + 2e-5; k = np.flatnonzero(d / loc > 40); k = k[np.r_[True, np.diff(k) > 2400]] if len(k) else k
    if len(k): print('sharp edges in', n, np.round(k[:14] / SR, 3))
fig, ax = plt.subplots(3, 1, figsize=(26, 19), height_ratios=(3, 3, 2)); spec(ax[0], mix, 0, DUR); spec(ax[1], sum(X[k] for k in NM[:5]), 0, DUR); [cuts(q, 0, DUR) for q in ax[:2]]
def mom(e, w): t, l = windows(e, w); return t + w / 2, l - .691
for n, c, lw in (('mix', 'k', 2), ('tick', 'orange', 1), ('strings', 'brown', 1), ('organ', 'purple', 1.5), ('brass', 'olive', 1), ('choir', 'magenta', 1), ('water', 'c', 1), ('metal', 'g', 1), ('air', 'gray', 1), ('wave', 'b', 1)): ax[2].plot(*mom(K[n], .4), c, lw=lw, label=n)
ax[2].set_ylim(-55, -8); ax[2].set_xlim(0, DUR); ax[2].grid(alpha=.3); ax[2].legend(ncol=11, fontsize=8, loc='lower center'); cuts(ax[2], 0, DUR, 'k'); [q.set_xticks(np.arange(0, DUR, 2.5)) for q in ax]; plt.tight_layout(); plt.savefig(os.path.join(OUT, 'snd_%s_all.png' % tag), dpi=62)
