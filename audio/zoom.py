"""py -3.13 audio/zoom.py file.png scene t0 t1 fmax [nfft]: close look at one dry scene"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, foley
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
p, s, a, b, fm = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:6]); nf = int(sys.argv[6]) if len(sys.argv) > 6 else 2048
t0, B, *_ = foley.render(s); x = sum(v for k, v in B.items() if not k.endswith('_w')).sum(1)[int((a - t0) * 48000):int((b - t0) * 48000)]
fig, ax = plt.subplots(2, 1, figsize=(18, 10), height_ratios=(3, 1)); ax[0].specgram(x + 1e-9, NFFT=nf, Fs=48000, noverlap=nf * 7 // 8, cmap='magma', vmin=-120, vmax=-35, xextent=(a, b)); ax[0].set_ylim(0, fm); ax[1].plot(np.arange(len(x)) / 48000 + a, x, lw=.4); ax[1].set_xlim(a, b); plt.tight_layout(); plt.savefig(p, dpi=65)
