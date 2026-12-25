"""py -3.13 audio/phone.py: what is left on a phone or a laptop (nothing below 220 Hz): loudness per shot and the worst falls. A sound that lives only below 100 Hz is silence there."""
import os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np
from synth import kweight, hp
from level import rd, windows, bad
from tl import SHOTS
x = hp(rd(os.path.join(H, 'film.wav')), 220, 4); e = (kweight(x) ** 2).sum(1); print('phone LUFS per shot: ' + ' '.join('%s %.1f' % (n, -.691 + 10 * np.log10(e[int(a * 48000):int(b * 48000)].mean())) for n, a, b in SHOTS))
for w in (.4, 1.): t, f, u = bad(*windows(e, w), w); print('%.1f s: worst fall in 1 s %.1f dB at %.2f, worst under the maximum of 10 s %.1f dB at %.2f' % (w, f.max(), t[f.argmax()], u.max(), t[u.argmax()]))
