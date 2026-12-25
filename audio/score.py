"""THE MUSIC: one passacaglia-like piece of 77 clock ticks (1 tick = 1.25 s), D minor with a flat second, written as an opening wedge.
Bass: goes DOWN by steps while they still do not know (D C Bb A G F E -> low D at the wall), sinks further under the wall (C, Bb, A), then climbs without a pause for 17 ticks
(Bb C Db D Eb F F# G Ab A) until the wave has the ship: low D. Top: only ever goes UP, from E3 to A6. Upper chords are minor ninths, half-diminished or suspended; nothing resolves.
Ostinato: two notes up, one back, through the notes of the chord, accent on every third: it climbs for ever (octaves fade in below and out above). Tick 1.25 -> .625 -> .3125 -> .156 s.
Every part returns {name: (dry, how much goes to the church)} for the whole film."""
import numpy as np
import synth as Y, inst as I, organ as O
from synth import SR, db, seed, phrase, pts, sstep, slow, pan2, lp, bp, hz, fade
from fast import desk
from tl import TICK, DUR, BLACK, EV, SH
N = int(round(DUR * SR)); T = np.arange(N) / SR; K = T / TICK; END = BLACK / TICK      # K = time in ticks, sources stop at END
# (tick, sounding bass, upper notes)            midi: 26 = D1, 38 = D2, 50 = D3, 62 = D4
CH = [(0, 38, (45, 50)), (2, 38, (45, 50, 52)), (4, 38, (45, 50, 52, 53)), (7, 36, (43, 50, 51, 55)), (9, 34, (43, 50, 55, 57)), (12, 33, (40, 50, 55, 57)), (13.5, 33, (40, 50, 52, 58)), (16, 31, (43, 50, 57, 58)),
      (17.5, 31, (43, 50, 52, 58)), (19.5, 29, (41, 50, 56, 60)), (21.5, 28, (43, 50, 55, 58)), (22.5, 26, (38, 45, 50, 53, 57, 64)), (24, 26, (38, 45, 50, 53, 57, 64, 69)), (25.5, 26, (39, 45, 51, 55, 57, 63, 67)), (26.5, 26, (43, 50, 55, 58, 62, 67, 70)),
      (28.5, 24, (36, 43, 51, 55, 60, 62, 67, 72)), (30.5, 24, (37, 43, 49, 53, 55, 61, 65, 72)), (32, 22, (34, 41, 49, 53, 60, 61, 65, 73)), (34.5, 21, (33, 40, 50, 52, 58, 62, 69, 74)), (36, 21, (33, 45, 50, 52, 55, 62, 64, 67, 76)), (38, 21, (33, 43, 50, 55, 58, 62, 67, 70, 77)),
      (40, 22, (34, 43, 50, 55, 57, 62, 67, 70, 79)), (42.5, 24, (36, 43, 51, 55, 58, 63, 65, 70, 79)), (43.5, 25, (37, 46, 53, 58, 60, 65, 70, 73, 80)), (45, 26, (38, 45, 53, 57, 62, 64, 69, 74, 81)), (46.5, 27, (39, 48, 55, 60, 62, 67, 72, 74, 82)), (48.5, 29, (41, 48, 56, 60, 65, 67, 72, 77, 84)),
      (50.5, 30, (42, 48, 57, 60, 64, 69, 72, 78, 84)), (52, 31, (43, 50, 58, 62, 67, 69, 74, 79, 86)), (53.5, 32, (44, 53, 60, 65, 67, 72, 77, 80, 88 - 1)), (55.5, 33, (45, 52, 57, 62, 64, 70, 74, 76, 81, 88)),
      (57, 26, (38, 45, 53, 57, 64, 69)), (58, 26, (38, 46, 55, 58, 62, 70)), (59, 26, (38, 45, 53, 57, 64, 72)), (60, 26, (38, 46, 55, 58, 67, 74)), (61, 26, (40, 46, 55, 58, 67, 76)),
      (62, 24, (36, 43, 55, 58, 62, 65, 74)), (63.5, 22, (34, 41, 53, 56, 61, 65, 72, 77)), (65, 21, (33, 40, 45, 50, 52, 57, 62, 64, 69, 74, 76, 81, 86, 88, 93)), (66.52, 21, (33, 40, 46, 50, 52, 58, 62, 64, 70, 74, 76, 81, 86, 88, 93)),
      (68, 22, (34, 42, 46, 51, 54, 58, 63, 65, 70, 75, 78, 82)), (70.5, 24, (36, 43, 51, 55, 60, 62, 67, 72, 74, 79)), (73, 26, (38, 45, 50, 53, 57)), (EV['nextSeen'] / TICK, 26, (38, 45, 50, 51, 53, 57)), (END, 0, ())]
def chord(k): return next(c for c in reversed(CH[:-1]) if c[0] <= k + 1e-6)
def curve(*p, x=K): return np.interp(x, [a for a, _ in p], [b for _, b in p])
def tied(voice):
    """voice(chord) -> notes; the same pitch in neighbouring chords stays held. -> [(tick, tick, midi)]"""
    out, on = [], {}
    for c in CH:
        now = set(voice(c)) if c[2] else set()
        for m in [m for m in on if m not in now]: out.append((on.pop(m), c[0], m))
        for m in now: on.setdefault(m, c[0])
    return sorted(out)
OFF = -70
# ------------------------------------------------------------------ organ: the registration. dB of every stop over ticks: ranks are drawn one after the other
REG = dict(
    sub16=[(16, OFF), (17.5, -14), (21.5, -5), (22.5, 1), (57, 2), (57.3, 4), (62, 4), (65, 2), (77, 3)],
    prin16=[(21.4, OFF), (22.4, -12), (23, -2), (36, 0), (57, 1), (62, 0), (77, 3)],
    bomb16=[(31.6, OFF), (32.2, -11), (36, -7), (46.5, -3), (53.5, 1), (57, 1), (57.25, -13), (61.7, -10), (62.1, -3), (65, 1), (70.5, -2), (73, -5), (76, 2), (77, 2)],
    ged8=[(11.8, OFF), (12.5, -13), (17.5, -7), (21.5, -2), (57, -1), (57.25, 4), (62, 3), (65, 0), (77, 1)],
    sal8=[(17.4, OFF), (18, -12), (21.5, -2), (25.5, 0), (57, 0), (57.2, -3), (61.8, -1), (62.1, 0), (73, -1), (77, 0)],
    prin8=[(21.3, OFF), (21.8, -14), (22.6, -3), (36, 0), (57, 1), (57.2, -2), (61.8, -1), (62.1, 1), (73, -1), (77, 1)],
    oct4=[(23.1, OFF), (23.4, -15), (24.6, -2), (36, 0), (57, 0), (57.3, -12), (61, -8), (61.8, -6), (62.1, -2), (65, 1), (70.4, 0), (70.8, -7), (73, -9), (73.4, OFF)],
    quint=[(24.1, OFF), (24.4, -16), (25.3, -3), (57, 0), (57.12, OFF), (61.8, OFF), (62.1, -6), (64.8, -4), (65, 0), (70.4, 0), (70.9, OFF)],
    oct2=[(24.7, OFF), (24.9, -16), (25.5, -5), (36, -1), (46.5, 2), (57, 3), (57.12, OFF), (61.8, OFF), (62.1, -4), (65, 4), (68, 4), (70.4, 2), (70.9, OFF)],
    mix=[(31.5, OFF), (32.2, -14), (38, -5), (46.5, 0), (53.5, 4), (57, 4), (57.1, OFF), (64.5, OFF), (65.1, 3), (68, 5), (70.2, 1), (70.6, OFF)],
    trp8=[(35.6, OFF), (36.2, -15), (46.5, -6), (53.5, -2), (57, -1), (57.1, OFF), (61.9, OFF), (62.2, -8), (65, -1), (68, -3), (70.4, -4), (70.8, OFF), (73.5, OFF), (74, -16), (76.5, -6), (77, -6)])
PED = ('sub16', 'prin16', 'bomb16')
def rank(stop):
    b = np.zeros((N, 2), np.float32); reg = REG[stop]; g = curve(*reg); ped = stop in PED
    for a, z, m in tied(lambda c: (c[1] + 12,) if ped else tuple(sorted(set((c[1] + 12,) + c[2])))):
        lo = a; hi = z
        seg = g[int(a * TICK * SR):int(z * TICK * SR)]
        if not len(seg) or seg.max() < -45: continue
        on = np.flatnonzero(seg > -45); lo = a + on[0] / SR / TICK                                                   # a stop that is drawn late speaks late
        v = 1. if ped else (.92 if m < 45 else 1. if m < 70 else .86) * (1.12 if m == chord(a)[2][-1] else 1)
        O.note(b, stop, m, lo * TICK, (hi - lo) * TICK - .015, v)
    if not ped: g = g + curve((25, 0), (27, -4), (56.9, -4), (57.2, 0), (61.8, 0), (62.2, -3), (65, 0), (67.8, 0), (68.4, -4), (72.8, -4), (73.5, 0))         # the held chord steps back behind the running figure
    return b * db(g).astype(np.float32)[:, None]
def ranks(*names): return lambda: dict(organ=(sum(rank(s) for s in names) * .30, 1.))
# ------------------------------------------------------------------ the climbing figure
def grid():
    """(tick, length, layer): the figure doubles its speed three times"""
    out = []; k = 9.
    while k < 73 - 1e-6:
        s = 1. if k < 16 else .5 if k < 25.5 else .25 if k < 36 else .125 if k < 57 else .25 if k < 62 else .125 if k < 70.5 else .25; out.append((k, s)); k += s
    return out
CEN = [(9, 53), (21.5, 60), (25.5, 63), (36, 67), (46.5, 71), (56.9, 76), (57, 60), (61.9, 67), (62, 64), (65, 77), (68, 75), (70.5, 69), (73, 58)]
OLV = [(9, -13), (16, -8), (21.5, -4), (25.5, -1), (36, -1), (57, 1), (57.2, 1), (62, 0), (65, -3), (68, 0), (73, -5)]
def figure():
    """-> [(tick, step, [(midi, weight)], accent)]"""
    out, n = [], 0
    for i, (k, s) in enumerate(grid()):
        c = chord(k); pc = sorted({m % 12 for m in c[2]}); n += 2 if i % 2 == 0 else -1; o, j = divmod(n, len(pc)); p = pc[j] + 12 * (o % 6); ce = float(np.interp(k, *zip(*CEN)))
        # the same pitch class in every octave, weighted by a hill around the centre: endless stairs
        w = [(m, float(np.exp(-.5 * ((m - ce - (o % 1)) / 7.) ** 2))) for m in range(36 + pc[j], 96, 12)]
        up = (j + (n // len(pc) % 2) * len(pc)) / (2 * len(pc))                                                       # inside two octaves the hill itself leans upwards, so that single notes are heard rising
        w = [(m, float(np.exp(-.5 * ((m - (ce - 9 + 18 * up)) / 5.5) ** 2))) for m, _ in w]; out.append((k, s, [(m, a) for m, a in w if a > .10], i % 3 == 0))
    return out
def ostinato():
    b = np.zeros((N, 2), np.float32); fig = figure(); lv = lambda k: float(db(np.interp(k, *zip(*OLV))))
    st = lambda k: [('ged8', 1.), ('fl4', .55)] if k < 21.5 else [('ged8', 1.), ('fl4', .7), ('prin8', .5)] if k < 25.5 else [('prin8', 1.), ('oct4', .8), ('ged8', .5)] if k < 36 else [('prin8', 1.), ('oct4', .85), ('oct2', .5)] if k < 46.5 else [('prin8', 1.), ('oct4', .9), ('oct2', .7), ('trp8', .6)] if k < 57 else [('ged8', 1.4)] if k < 62 else [('prin8', 1.), ('oct4', .85), ('oct2', .6), ('trp8', .5)] if k < 70.5 else [('ged8', 1.), ('prin8', .7)]
    for k, s, ns, ac in fig:
        for m, w in ns:
            for q, g in st(k): O.note(b, q, m, k * TICK, s * TICK * (.97 if s > .3 else .74), w * g * lv(k) * (1.35 if ac else .80), 1.1, key=1)
    return dict(organ=(b * 1.65, .36))
# ------------------------------------------------------------------ strings
def section(inst, voice, a, b, players, width, pan, dyn, vel=.8, art='', key=0, brk=True):
    """one desk follows one voice of the chords between ticks a and b; long notes are bowed again every 4 ticks"""
    ns = []
    for i, c in enumerate(CH[:-1]):
        k0, k1 = max(a, c[0]), min(b, CH[i + 1][0]); m = voice(c)
        if k1 - k0 < .05 or m is None: continue
        if ns and ns[-1][2] == m and abs(ns[-1][0] + ns[-1][1] - k0) < 1e-6 and ns[-1][1] + k1 - k0 <= 4.1: ns[-1][1] += k1 - k0
        else: ns.append([k0, k1 - k0, m])
    out = np.zeros((N, 2), np.float32); f = lambda t: db(np.interp(t / TICK, [q for q, _ in dyn], [g for _, g in dyn]))
    for h, (k, d, m) in enumerate(ns):                                                                               # every bow is its own sound and lasts into the next one: no hole between bows
        t0, x = desk(inst, k * TICK, d * TICK + .10, m, vel, players, width, pan, f, art, (key, h)); i = int(round(t0 * SR)); j = max(0, -i); i = max(0, i); n = min(len(x) - j, N - i); out[i:i + n] += x[j:j + n].astype(np.float32)
    return out
def up(j): return lambda c: c[2][min(j, len(c[2]) - 1)]
B = [(0, 0), (21.5, 0), (57, 1), (77, 2)]; S = section
def strings_low():
    x = S('basses', lambda c: c[1] if c[1] >= 28 else c[1] + 12, 0, END, 4, .25, .25, B, .8) * 1.0 + S('celli', lambda c: c[2][0], 0, END, 5, .35, .35, B, .8, key=1) + S('celli', lambda c: min(c[2][1], 57), 0, END, 4, .35, .1, B, .7, key=2) * .8
    x += S('celli', lambda c: c[2][0] if len(c[2]) < 7 else None, 57, 62, 6, .4, .2, [(57, 0), (62, 3)], .9, 't', key=9) * .9 + S('celli', lambda c: c[2][1], 73, END, 6, .4, .2, [(73, -4), (END, 4)], .9, 't', key=10) * .9
    return dict(strings=(x * .50, .55))
def strings_mid():
    x = S('violas', lambda c: min(m for m in c[2] if m >= 50), 2, END, 5, .4, -.05, [(2, -12), (4, -4), (9, -2), (57, 0), (77, 1)], .7, key=3) * .8 + S('violas', lambda c: ([m for m in c[2] if m >= 50] + [50, 53])[1], 4, END, 5, .4, -.2, [(4, -10), (7, -3), (57, 0), (77, 1)], .7, key=4) * .8
    x += S('violas', lambda c: c[2][-2], 19.5, 57, 6, .5, .3, [(19.5, -14), (21.5, -4), (57, 0)], .75, 't', key=7) * .7
    return dict(strings=(x * .50, .55))
def strings_top():
    # the line on top: one long rising scale of thin, cold violins, later a tremolo of the whole section
    line = [(4, 64), (7, 65), (9, 67), (12, 69), (13.5, 70), (16, 72), (17.5, 74), (19.5, 75), (21.5, 76), (24, 77), (25.5, 79), (28.5, 80), (32, 82), (34.5, 84), (36, 86)]
    hi = lambda c: next((m for k, m in reversed(line) if k <= c[0] + 1e-6), None)
    x = S('violins', hi, 4, 36, 6, .6, -.4, [(4, -16), (9, -9), (17.5, -6), (21.5, -4), (36, -4)], .55, key=5) * .55
    x += S('violins', lambda c: min(max(c[2]), 86) if len(c[2]) > 5 else None, 22.5, 57, 8, .7, -.45, [(22.5, -12), (25.5, -3), (57, 0)], .75, 't', key=6) * .6
    x += S('violins', lambda c: min(max(c[2]), 88) if len(c[2]) > 5 else None, 62, 73, 8, .7, -.45, [(62, -6), (65, 0), (73, -3)], .8, 't', key=8) * .6
    return dict(strings=(x * 1.0, .55))
def chop():
    """short bows, .3125 s: the drive under the figure"""
    out = np.zeros((N, 2), np.float32)
    for inst, lo, pan, key in (('celli', 38, .3, 0), ('violas', 50, -.15, 1), ('basses', 28, .3, 2)):
        for a, b in ((26.5, 36), (36, 46.5), (46.5, 57), (62, 65), (65, 70.5)):
            ns = []
            for q in range(int(round((b - a) * 4))):
                k = a + q / 4; c = chord(k); u = [c[1] + 12, c[1] + 12, c[2][1]] if key != 1 else [m for m in c[2] if m >= 50][:3]; m = u[q % len(u)]
                while m < lo: m += 12
                while m >= lo + 15: m -= 12
                if key == 2 and q % 2: continue
                ns.append((k * TICK, .16, m, .95 if q % 3 == 0 else .62, 's'))
            t0, x = phrase(inst, ns, 4, .35, pan, key=('chop', key)); i = int(round(t0 * SR)); n = min(len(x), N - i); out[i:i + n] += x[:n].astype(np.float32)
    g = db(curve((26, -9), (28.5, -4), (36, -2), (57, 1), (65, -2), (70.5, -4))).astype(np.float32); return dict(strings=(out * g[:, None] * 1.9, .35))
# ------------------------------------------------------------------ brass that only pushes, men that only hum
SW = [  # tick from, to, notes, loudness, power of the crescendo
    (17.5, 19.5, (38, 43), .5, 1.3), (19.5, 21.5, (41, 50), .55, 1.3), (21.5, 22.5, (40, 50), .65, 1.6), (22.5, 25.5, (38, 45, 50), .85, .8), (25.5, 26.5, (39, 45, 51), .8, .7), (26.5, 28.5, (38, 43, 50), .8, 1.), (28.5, 30.5, (36, 43, 51), .8, 1.), (30.5, 32, (37, 43, 53), .85, 1.2),
    (32, 34.5, (34, 41, 49, 53), .95, .5), (34.5, 36, (33, 40, 46), .7, 1.3), (36, 38, (33, 45, 52), .8, 1.), (38, 40, (33, 43, 50), .85, 1.), (40, 42.5, (34, 43, 50), .9, .9), (42.5, 43.5, (36, 43, 51), .9, 1.), (43.5, 45, (37, 46, 53), .95, .9), (45, 46.5, (38, 45, 53), .95, 1.),
    (46.5, 48.5, (39, 48, 55), 1., 1.), (48.5, 50.5, (41, 48, 56), 1., 1.), (50.5, 52, (42, 48, 57), 1., 1.2), (52, 53.5, (43, 50, 58), 1.05, 1.), (53.5, 55.5, (44, 53, 56, 60), 1.1, .5), (55.5, 57, (45, 52, 58), 1.1, .7), (57, 62, (38,), .5, .7), (62, 63.5, (36, 43, 55), .95, 1.), (63.5, 65, (34, 41, 53), 1., 1.),
    (65, 68, (33, 45, 52, 57), 1.1, .45), (68, 70.5, (34, 46, 54), 1., .6), (70.5, 73, (36, 43, 51), .85, .6), (73, END, (38, 45, 50), 1.1, 1.)]
def swells(inst, players, width, pan, pick, floor, key):
    out = np.zeros((N, 2), np.float32)
    for a, b, ns, v, pw in SW:
        for j, m in enumerate(pick(ns)):
            f = lambda t: floor + (1 - floor) * np.clip((t / TICK - a) / (b - a), 0, 1) ** pw; t0, x = desk(inst, a * TICK, (b - a) * TICK + .12, m, v, players, width, pan + .15 * (j - 1), f, '', (key, a, j)); i = int(round(t0 * SR)); j0 = max(0, -i); i = max(0, i); n = min(len(x) - j0, N - i); out[i:i + n] += x[j0:j0 + n].astype(np.float32)
    return out
def brass():
    x = swells('tbn', 3, .25, .30, lambda n: n, .38, 'tb') * .75 + swells('horn', 4, .35, -.35, lambda n: [m + 12 if m < 45 else m for m in n][-2:], .45, 'hr') * .7; return dict(brass=(x * .42, .8))
def choir():
    out = np.zeros((N, 2), np.float32); D = lambda *p: (lambda t: db(np.interp(t / TICK, [a for a, _ in p], [b for _, b in p])))
    g = [(22.5, -12), (32, -5), (57, 0), (57.3, 2), (62, 2), (65, 3), (73, 1), (END, 4)]
    for j, (inst, voice) in enumerate((('oo', lambda c: c[2][0] + (12 if c[2][0] < 38 else 0)), ('oo', lambda c: min(c[2][1], 57)), ('oo', lambda c: min(m for m in c[2] if m >= 50)))): out += section(inst, voice, 22.5, END, 5, .7, (-.2, .2, 0)[j], g, .8, key=20 + j)
    for j, voice in enumerate((lambda c: c[2][1], lambda c: ([m for m in c[2] if m >= 50] + [53])[1])): out += section('ah', voice, 46.5, 57, 5, .8, .2 * (2 * j - 1), [(46.5, -10), (53.5, -2), (57, 0)], .8, key=30 + j) * .7 + section('ah', voice, 65, 70.5, 5, .8, .2 * (2 * j - 1), [(65, 0), (70.5, -5)], .8, key=40 + j) * .8
    return dict(choir=(out * .34, 1.1))
# ------------------------------------------------------------------ the clock, the floor
def clock():
    """tick on every beat from the first second to the last; the half from `peaks`, quarters from `wheel`. alone again at the end"""
    b = np.zeros((N, 2), np.float32); fl = np.zeros((N, 2), np.float32)
    def put(k, g, **a):
        x, d = O.tick(int(round(k * 8)), 1., **a); i = int(round((k * TICK + (.0 if k else .03) - d) * SR)); j = max(0, -i); i = max(0, i); n = min(len(x) - j, N - i); b[i:i + n] += pan2(x[j:j + n], .06 if a.get('tock') else -.06).astype(np.float32) * db(g).astype(np.float32)
    for k in range(77): put(k, 0, tock=k % 2 == 1) if k * TICK < BLACK else None
    for k in np.arange(19.5, 73, 1.): k = round(k * 2) / 2; put(k, np.interp(k, [19.5, 22, 57, 73], [-12, -6, -4, -6]), tock=True, small=False)
    for k in np.arange(36.25, 73, .5): put(k, np.interp(k, [36, 46, 73], [-13, -8, -9]), small=True)
    for k in range(22, 77):                                                                                          # the body of a very big drum far below the clock
        if k in (22,): continue
        x = I.taiko(.9, 43. if k % 2 else 47., 0, seed('tk', k)); x = lp(x, 190, 2); i = int((k * TICK - .002) * SR); n = min(len(x), N - i); fl[i:i + n] += (x[:n] * db(np.interp(k, [23, 36, 57, 62, 77], [-7, -3, 0, 0, 1]))).astype(np.float32)
    return dict(tick=(b, .16), brass=(fl * .5, .35))
def floor_():
    """pure low tone on the bass note, with its octave: it glides, it never stops"""
    m = np.interp(K, sum([[c[0], CH[i + 1][0] - .06] for i, c in enumerate(CH[:-1])], []), sum([[c[1] - 12 * (c[1] > 34)] * 2 for c in CH[:-1]], [])); f = hz(m); r = seed('floor'); ph = 2 * np.pi * np.cumsum(f * (1 + .0012 * slow(N, r, .5, 1))) / SR
    g = db(curve((0, -9), (4, -6), (9, -8), (12, -14), (17.5, -13), (19.5, -7), (22.5, 0), (57, 2), (57.5, 4), (62, 2), (77, 4))) * (1 - sstep(K, END - .06, END)); lo = np.clip((f - 24) / 14, .35, 1); y = np.sin(ph) * lo + np.sin(2 * ph + .5) * (.62 + .3 * (1 - lo)) + .16 * np.sin(3 * ph + 1); return dict(brass=((y * g * .26)[:, None].repeat(2, 1).astype(np.float32), .0))
PARTS = dict(organ_a=ranks('ged8', 'sal8'), organ_b=ranks('prin8', 'trp8'), organ_c=ranks('oct4', 'quint', 'oct2'), organ_d=ranks('mix'), organ_p=ranks(*PED), ostinato=ostinato, strings_low=strings_low, strings_mid=strings_mid, strings_top=strings_top, chop=chop, brass=brass, choir=choir, clock=clock, floor=floor_)
ORDER = ('strings_low', 'strings_mid', 'chop', 'choir', 'brass', 'strings_top', 'organ_a', 'organ_b', 'organ_c', 'organ_d', 'organ_p', 'ostinato', 'clock', 'floor')
def render(name):
    """dry + church. the church: 34 m of stone, 4.6 s below, 1.6 s above, so that fast notes stay readable"""
    import space; H = space.hall((4.6, 3.6, 1.5), 1.5, 5, .030, 1., .5, 6500); e = (1 - sstep(T, BLACK - .02, BLACK + .05)).astype(np.float32)[:, None]; out = {}
    for k, (x, w) in PARTS[name]().items(): x = np.float64(x) * e; out[k] = x * (.9 if w > .5 else 1.) + (space.convolve(x, H) * w * .8 if w else 0)
    return out
