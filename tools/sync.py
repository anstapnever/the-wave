"""py -3.13 tools/sync.py: is there a real attack in the effects next to every event of the film?"""
import sys, glob, numpy as np, soundfile as sf, os
sys.path.insert(0, 'audio')
from tl import EV
W = {}
for f in ['audio/film.wav'] + glob.glob('audio/stems/*fx*.wav') + glob.glob('audio/stems/*sfx*.wav'): W[f] = sf.read(f, always_2d=True)
for f, (x, r) in W.items():
    x = x.mean(1); h = r // 200; e = np.array([np.sqrt((x[i:i + 2 * h] ** 2).mean()) for i in range(0, len(x) - 2 * h, h)]); d = 20 * np.log10(e + 1e-6); fl = np.array([d[i:i + 20].mean() - d[max(0, i - 24):max(1, i - 2)].mean() for i in range(len(d) - 20)])
    print(os.path.basename(f)); print('  '.join(f'{k}:{(np.argmax(fl[int(t*200)-30:int(t*200)+30])-30)*5:+d}ms/{fl[int(t*200)-30:int(t*200)+30].max():.1f}dB' for k, t in EV.items() if .3 < t < 95))
