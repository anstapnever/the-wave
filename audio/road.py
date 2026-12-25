"""The road of loudness: LUFS of the music alone (short-term) over seconds of the film. It only ever goes up. Effects are placed relative to it."""
import numpy as np
MUSIC = [(0, -25.6), (5, -25.2), (11, -24.8), (20, -23.2), (24.4, -21.8), (26.9, -20.2), (28.6, -17.6), (31.2, -16.4), (40, -16.1), (53, -15.9), (65, -15.6), (71.2, -15.1), (77.5, -14.7), (81.3, -14.3), (85, -14.0), (91.2, -13.2), (95.6, -12.5), (96.25, -12.5)]
def road(t): return np.interp(t, *zip(*MUSIC))
