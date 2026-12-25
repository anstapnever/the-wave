"""THE EFFECTS. Scene by scene; every sound is placed by the table CUE, so the director can correct it without reading the code."""
import numpy as np
import synth as Y, fxlib as F
from synth import SR, db, seed, bp, lp, hp, sstep, pan2, fade, tv, slow, nrm
from snd import level, st, hydra, steam, latch, plate, add, scrape, clang
from ud_lib import thud, whoosh, clunk
from tl import EV, SH, SHOTS, DUR, BLACK, TICK, steps
from road import road
#  name        time (s of the film)         pan -1..1  distance m   dB against the music (loudest .4 s)
CUE = dict(
    jet_in    =(0.,                          -.05, 45,  2.0),   # the ship comes at us, engines above the water
    hull      =(EV['touch'],                 -.10, 28,  4.5),   # floats hit
    water_in  =(EV['touch'] + .02,           -.10, 24,  4.0),   # two walls of water
    settle    =(EV['settle'] - .5,           -.12, 18, -3.0),   # hull rocks, engines die
    latch1    =(EV['hatchOpen'] - .06,        .0,   2,  2.5),   # bolts, then the hatch falls open on its oil
    hatch_run =(EV['hatchOpen'],              .0,   3,  0.5),
    ramp      =(EV['hatchDown'],              .05,  4,  4.0),   # the ramp lands in the sea
    robot_in  =(EV['robotIn'] - .10,         -.05, 35,  2.5),
    friend_in =(EV['friendIn'],               .10, 35, -0.5),
    hero_in   =(EV['heroIn'],                 .02, 30,  1.5),
    rib_tear  =(EV['ribUp'] - .15,            .15, 10,  2.0),
    rib_free  =(EV['ribFree'],                .15, 10,  3.5),
    rib_pour  =(EV['ribFree'] + .02,          .15, 10,  1.0),
    chair     =(EV['see'] - .30,             -.10,  2, -5.0),   # the pilot stops and leans in
    suit_turn =(EV['turn'],                   .0,   2, -6.0),
    panel     =(EV['shout'],                 -.20,  1, -3.0),   # radio key, switches
    fist      =(EV['alarm'],                  .25,  1,  1.5),   # hits the alarm
    alarm     =(EV['alarm'] + .03,            .30,  2,  0.5),
    grab      =(EV['grab'],                   .0,   2, -0.5),
    strain    =(EV['grab'] + .10,             .0,   2, -0.5),
    snap      =(EV['snap'],                   .05,  2,  3.5),
    tip       =(EV['tip'],                   -.10,  4,  0.5),
    slab      =(EV['slab'],                  -.05,  3,  4.5),   # the frame comes down on him
    pinned    =(EV['slab'] + .45,             .0,   3, -2.0),
    wall_take =(SH['wall'][0] + 1.25,         .0, 900,  0.5),   # the frame of the picture is taken by the wall
    unfold    =(EV['unfold'],                 .10,  6,  1.5),   # legs unlock into wheels
    spin      =(EV['spin'] - .15,             .05,  6,  2.0),
    race      =(SH['race'][0],                .0,   5,  3.0),
    brake     =(SH['lift'][0],                .25,  6,  1.5),
    throw     =(EV['throwSlab'],             -.10,  5,  2.0),
    slab2     =(EV['throwSlab'] + .80,       -.55, 11,  4.0),
    scoop     =(EV['scoop'],                 -.05,  5,  0.5),
    plume     =(SH['window2'][0],             .15, 60, -3.0),
    arrive    =(EV['arriveShip'],             .30,  5,  2.0),
    shove     =(EV['heroIn2'],                .05,  4,  1.5),
    sill      =(EV['swept'] - .45,           -.10,  2, -2.0),
    swept     =(EV['swept'],                 -.05,  3,  2.0),   # the sea lifts him and takes him sideways
    hatch_up  =(EV['swept'] + .30,            .0,   3,  0.5),
    hit       =(EV['hit'],                    .0,  50, 10.0),   # the front of the wave runs under the ship
    hit_hull  =(EV['hit'] + .06,             -.05, 45,  8.0),
    heel      =(EV['hit'] + .75,             -.05, 45,  1.0),
    jet_water =(SH['flood'][0],               .0,   2,  2.0),
    body_hit  =(SH['flood'][0] + .48,         .25,  2,  2.0),
    slam      =(EV['slam'],                  -.05,  3,  5.0),
    lock      =(EV['slam'] + .10,            -.05,  3,  1.5),
    hull_spray=(SH['hull'][0],                .0,   3,  1.0),
    tumble    =(SH['tumble'][0],              .0,   2,  1.0),
    break_top =(EV['over'] - .55,            -.05, 60,  2.5),   # through the ridge, water falls off the hull
    tips      =(EV['over'],                  -.05, 60,  1.0),
    slide     =(SH['slide'][0],               .0,  60, -1.0),
    engines   =(EV['engines'],                .05, 60,  0.5),
    fog       =(EV['fogOpen'],               -.20,  8, -3.0),
    far_next  =(EV['nextSeen'],               .0, 5000, 3.0))
IN = ('hatch', 'window', 'pilot', 'peaks', 'shout', 'window2', 'look', 'taken', 'flood', 'tumble')                      # the ear is inside the ship
ROOMS = {}
def room(k):
    if k not in ROOMS: ROOMS[k] = dict(lock=lambda: Y.room((3.6, 2.9, 2.3), (.3, 1.), rt=(.75, .48, .22), seedv=3, tail=.42, pre=.004, air=6500), cab=lambda: Y.room((2.7, 3.2, 2.1), (.2, .8), rt=(.32, .20, .10), seedv=4, tail=.28, pre=.003, air=6000), sea=lambda: Y.room((90, 120, 60), (6, 20), rt=(1.5, 1.0, .35), seedv=6, tail=.16, pre=.05, er=.12, air=5200))[k]()
    E, D = ROOMS[k]; return lp(E + D, 2600, 1) if k == 'sea' else E + D
class Scene:
    """one stretch of film; buses water, metal, air, wave. rm = the room everything here sounds in. fin / fout = cross-fade at the cuts, seconds"""
    def __init__(s, a, b, rm='sea', fin=.07, fout=.10, pre=.0): s.a, s.b, s.rm, s.fin, s.fout = a, b, rm, fin, fout; s.t0 = max(0., a - .3 - pre); s.pre = pre; s.n = int((min(DUR, b + max(fout, .1) + .3) - s.t0) * SR); s.B = {}
    def put(s, bus, x, t, rel, pan=0., dist=3., win=.4, side=None):
        """x is brought to `rel` dB against the music in its loudest window, air and distance take the top away; t = when sample 0 sounds"""
        x = st(x).astype(float); f = 15000 / (1 + dist / 26) if dist < 4000 else 90
        if f < 11000: x = lp(x, max(f, 60), 1)
        if pan: a = (np.clip(pan, -1, 1) + 1) * np.pi / 4; w = 1 - .5 * abs(pan); m = x.mean(1, keepdims=True); x = (m + (x - m) * w) * np.array([np.cos(a), np.sin(a)]) * 1.414
        x = x * db(road(t + .2) + rel - level(x, min(win, len(x) / SR * .8))); c = .7 if rel < 6 else 1.1; x = np.tanh(x / c) * c; b = s.B.setdefault(bus, np.zeros((s.n, 2))); i = int(round((t - s.t0) * SR)); j = max(0, -i); i = max(0, i); m = min(len(x) - j, s.n - i)
        if m > 0: b[i:i + m] += x[j:j + m]
    def cue(s, bus, x, name, dt=0., rel=0., win=.4): t, p, d, g = CUE[name]; s.put(bus, x, t + dt, g + rel, p, d, win)
    def done(s):
        t = np.arange(s.n) / SR + s.t0; g = (sstep(t, s.a - s.fin * .5 - s.pre, s.a + s.fin * .5) if s.a > 0 else np.ones(s.n)) * (1 - sstep(t, s.b - s.fout * .35, s.b + s.fout * .65) if s.b < DUR else 1); out = dict(t0=np.array(s.t0)); h = room(s.rm)
        for k, x in s.B.items(): out[k] = (x + (Y.conv(x, h) if k != 'wave' else 0)) * np.sqrt(g)[:, None]
        return out
def feet(s, shot, who, t0, t1, per, rel, pan, dist, size=1., jit=.06, v=1., pre=None):
    """foot falls of one person in one shot: from audio/steps.json if the director wrote them, otherwise regular but never equal. x is a pan if it lies in -1..1; metres are ignored (the camera travels), then the pan of the shot counts"""
    a, b = SH[shot]; q = [x for x in steps() if x.get('who') == who and a - .02 <= x['t'] < b]; r = seed('feet', shot, who)
    if q: L = [(x['t'], float(np.clip(x.get('x', pan) if abs(x.get('x', pan)) <= 1 else pan, -.8, .8))) for x in q]
    else:
        L, t = [], t0
        while t < t1: L.append((t, pan + .05 * (-1) ** len(L))); t += per * (1 + jit * r.normal())
    for k, (t, p) in enumerate(L):
        z = seed('foot', shot, who, k); x = F.machine_step(z, v) if who == 'robot' else F.wade(z, size, v * z.uniform(.8, 1.15), per > .24); s.put('water' if who != 'robot' else 'metal', x, t - (.10 if who == 'robot' else 0), rel + z.uniform(-1.8, 1.2) + (1. if k % 2 else 0), p, dist, .3)
def breaths(s, t0, t1, per, rel, hard=.5, pan=0., key=0):
    k, t = 0, t0
    while t < t1: r = seed('br', key, k); q = per * r.uniform(.93, 1.08); s.put('air', F.breath(r, q * .40, q * .50, hard, q * .06), t, rel + r.uniform(-1, 1), pan, 1); t += q; k += 1
# ======================================================================================================================== scenes
def land():
    s = Scene(0, 2.5, fout=.10); r = seed('land'); T = EV['touch']; d = 2.9; e = np.interp(np.linspace(0, d, 60), [0, .35, .9, T, T + .35, 2.3, d], [.62, .80, 1., .95, .62, .40, .34]); s.cue('air', F.jet(d, r, e, ((0, .013), (.36, .0025), (1, .002)), 2.), 'jet_in')
    s.cue('metal', F.big_plate(r, 47, 1.7, .22, soft=420), 'hull'); s.cue('metal', thud(r, 38, .20, 1.6, 200), 'hull', 0, 1.); s.cue('metal', F.groan(r, 1.1, (52, 40, 33)), 'settle', -.35, -.5)
    s.cue('water', F.seaimpact(r, 2.6, [(0, 1.), (.16, .55), (.42, .45)]), 'water_in'); u = tv(1.9); s.cue('water', F.torrent(1.9, r, [.15, .8, 1, .85, .6, .45, .3]) , 'water_in', .05, -2.); s.cue('water', F.pour_off(1.3, r, [.3, 1, .8, .6]), 'settle', 0, 1.); return s
def hatch():
    s = Scene(*SH['hatch'], 'lock'); r = seed('hatch'); a, b = EV['hatchOpen'], EV['hatchDown']; s.cue('metal', latch(r, 190, 1., 1.4), 'latch1'); s.cue('metal', latch(r, 230, 1.), 'latch1', -.13, -4); s.cue('metal', lp(hydra(r, b - a + .02), 2600, 1), 'hatch_run'); s.cue('metal', steam(r, .8, 350, 3600, .03, .25), 'hatch_run', .02, -4.)
    s.cue('metal', F.groan(r, .8, (44, 62, 50), rough=.7), 'hatch_run', .1, -1.5); s.cue('metal', F.slam(r, 61), 'ramp'); s.cue('water', F.seaimpact(r, 1.6, [(0, .8), (.09, .5)], .8), 'ramp', .01, -1.); s.cue('water', F.pour_off(1.2, r, [.4, 1, .6, .3]), 'ramp', .15, -6); breaths(s, 2.62, 5., 1.5, -4.5, .3, -.15, 'h'); s.put('metal', lp(plate(r, 240, .4, .03, .4, .5, .8), 1800, 1), 4.45, -5., .1, 2); return s
def out():
    s = Scene(*SH['out'], fout=.12); r = seed('out'); s.cue('metal', F.machine_step(r, 1.), 'robot_in'); s.cue('water', F.seaimpact(r, 1.4, [(0, 1.)], .8), 'robot_in', .10, -1.5); feet(s, 'out', 'robot', EV['robotIn'] + .75, 8.7, .74, -2.5, -.12, 45)
    s.cue('water', F.wade(r, 1.5, 1.2), 'friend_in'); feet(s, 'out', 'friend', EV['friendIn'] + .62, 8.7, .58, -6, .14, 45); s.cue('water', F.seaimpact(r, 1.1, [(0, 1.)], .7), 'hero_in', 0, -1); s.cue('water', F.wade(seed('hi'), 1.5, 1.3), 'hero_in', .01); feet(s, 'out', 'hero', EV['heroIn'] + .60, 8.7, .55, -5, .02, 40); s.put('metal', F.groan(r, 1.6, (24, 31, 27), rough=.8), 5.05, -5, 0, 60); s.put('water', F.pour_off(2., r, [.8, .5, .3, .15]), 5., -7, 0, 50); return s
def wade_():
    s = Scene(*SH['wade']); a, b = SH['wade']; feet(s, 'wade', 'hero', a + .16, b, .53, 1.5, -.12, 9, 1.05); feet(s, 'wade', 'friend', a + .38, b, .57, -.5, .28, 12, 1.15); feet(s, 'wade', 'robot', a + .05, b, .79, .5, .05, 26); r = seed('w'); s.put('metal', F.groan(r, 1.2, (30, 38, 26)), a + 1.6, -6, .05, 30); return s
def window():
    s = Scene(*SH['window'], 'cab', fout=.09); r = seed('window'); a, b = SH['window']; breaths(s, a + .08, b, 1.55, -2., .3, .15, 'wi'); s.put('metal', F.groan(r, 1.4, (26, 35, 24)), a + .35, -5, -.2, 5)
    for k, (t, p) in enumerate(((.52, -.45), (1.21, .35))): s.put('metal', lp(plate(seed('wsw', k), 430, .5, .012, .12, 1., .6), 2600, 1), a + t, -6, p, 1)
    s.put('air', whoosh(r, .6, .45, (220, 540, 260), .9), a + .85, -5, .2, 1)
    for k in range(4): s.put('water', lp(F.wade(seed('wfar', k), 1.3, 1.), 380, 2), a + .2 + .52 * k, -8, -.1, 30)
    return s
def wreck():
    s = Scene(*SH['wreck']); r = seed('wreck'); a, b = SH['wreck']; s.cue('metal', F.tear(r, 1.12), 'rib_tear'); s.cue('metal', lp(hydra(r, 1.15), 1800, 1), 'rib_tear', 0, -5); s.cue('metal', F.big_plate(r, 71, 1.5, .24), 'rib_free'); s.cue('water', F.seaimpact(r, 1.7, [(0, 1.), (.12, .5)], .8), 'rib_free', .01, -1.); s.cue('water', F.pour_off(1.75, r, [.3, 1, .9, .7, .5, .35, .25], 620, .016), 'rib_pour'); s.cue('water', F.pour_off(1.1, r, [0, .4, .8, 1]), 'rib_tear', .1, -4); s.cue('metal', F.groan(r, 1.3, (26, 40, 30)), 'rib_free', .35, -5)
    for t, w, p in ((a + .22, 'hero', -.45), (a + .95, 'friend', -.7), (a + 2.62, 'hero', -.4)): s.put('water', F.wade(seed('wk', t), 1., .8), t, -5, p, 6)
    s.put('metal', F.machine_step(seed('wr'), 1.), a + .02, -1, .2, 12); return s
def legs():
    s = Scene(*SH['legs']); a, b = SH['legs']; feet(s, 'legs', 'hero', a + .10, b, .46, 4., .0, 1.2, 1.25, v=1.2); r = seed('legs'); s.put('water', F.pour_off(b - a + .2, r, [.5, .8, .6, .9, .6, .8]), a, -5.5, 0, 1.5); breaths(s, a + .05, b, 1.35, -5, .7, 0, 'l'); return s
def pilot():
    s = Scene(SH['pilot'][0], SH['peaks'][1], 'cab', fout=.09); r = seed('pilot'); a = SH['pilot'][0]
    for k, (t, p) in enumerate(((.28, -.5), (.46, -.45), (.92, .4), (1.02, .45))): s.put('metal', lp(plate(seed('sw', k), 520, .5, .010, .12, 1.2, .5), 3200, 1), a + t, -7, p, 1)
    s.cue('metal', F.groan(r, .55, (60, 85, 70), (190, 300, 460, 700, 1050), .6, .02), 'chair'); s.cue('air', whoosh(r, .5, .5, (260, 620, 300), .9), 'chair', .05, -1); breaths(s, a + .1, EV['see'], 1.55, -4.5, .3, .1, 'p'); breaths(s, EV['see'] + .75, SH['peaks'][1], 1.35, -3.5, .75, .05, 'p2'); s.put('metal', F.groan(r, 1.9, (22, 34, 29, 41)), 24.9, -5.5, -.1, 6); return s
def reveal():
    s = Scene(*SH['reveal']); r = seed('rev'); a, b = SH['reveal']; s.cue('water', F.wade(r, 1.1, .9), 'suit_turn', 0, 2.); s.put('water', F.wade(seed('rv2'), 1., .7), a + .12, -5, -.1, 2); s.put('water', F.wade(seed('rv3'), 1., .6), 28.55, -7, .1, 2); breaths(s, a + .15, 28.4, 1.5, -4.5, .5, 0, 'r'); s.put('air', F.breath(r, 1.0, 1.5, .9, .35), 28.45, -4, 0, 1); breaths(s, 31.0, b, 1., -7, .9, 0, 'r2')
    s.put('water', F.pour_off(3., r, [.6, .3, .2, .1]), a, -8, 0, 2); return s
def shout():
    s = Scene(*SH['shout'], 'cab', fout=.08); r = seed('sh'); a, b = SH['shout']; s.cue('metal', latch(r, 420, .7, .5), 'panel'); s.cue('air', bp(r.standard_normal(int(.42 * SR)), 480, 2100, 2) * np.clip(1 + .8 * slow(int(.42 * SR), r, .012, 1), 0, 3), 'panel', .06, -2.5); s.cue('metal', thud(r, 92, .05, 1.4, 1100), 'fist'); s.cue('metal', plate(r, 230, .8, .03, .3, 1., .9), 'fist', 0, -2); s.cue('metal', F.alarm(b - EV['alarm'] + .1, r), 'alarm'); s.put('metal', F.groan(r, .7, (40, 70, 55)), a + .1, -3, -.3, 3); return s
def run():
    s = Scene(*SH['run'], fout=.10); a, b = SH['run']; r = seed('run'); feet(s, 'run', 'hero', a + .06, b, .30, 2.5, .0, 5, 1.2, .05, 1.2); s.put('water', F.pour_off(b - a + .2, r, [.7, .9, .8, 1, .9]), a, -3.5, 0, 4); breaths(s, a + .1, b, .80, -5, 1., 0, 'ru'); return s
def grab():
    s = Scene(SH['grab'][0], SH['trap'][1], fout=.12); a, b = SH['grab'][0], SH['trap'][1]; r = seed('grab')
    for k, t in enumerate((.05, .32, 1.05, 1.95, 2.3)): s.put('water', F.wade(seed('gw', k), 1.05, 1.), a + t, -1.5, (-.2, .15)[k % 2], 3)
    s.cue('metal', plate(r, 180, .9, .05, .5, 1., .9), 'grab'); s.cue('metal', F.tear(r, EV['snap'] - EV['grab'] - .08), 'strain'); s.cue('metal', F.cable(r), 'snap'); s.cue('metal', F.cable(seed('c2')), 'snap', -.31, -3.); s.cue('water', F.seaimpact(r, 1.1, [(0, 1.)], .7), 'snap', .10, -3.); s.cue('metal', F.big_plate(r, 118, 1.2, .16), 'snap', .02, -2.); s.put('water', F.pour_off(1.3, r, [1, .7, .4, .3]), EV['snap'] + .1, -3, 0, 3)
    s.cue('metal', F.groan(r, .72, (30, 44, 72), (52, 83, 126, 180, 270, 400, 610), .8, .12, (0, .4, .8, 1, .9)), 'tip'); s.cue('metal', F.big_plate(r, 49, 2.1, .30), 'slab'); s.cue('metal', clang(r, 1.6), 'slab', .004, -8); s.cue('metal', F.big_plate(seed('b2'), 66, 1.4, .2), 'slab', .27, -4.); s.cue('water', F.seaimpact(r, 1.8, [(0, 1.), (.24, .5)]), 'slab', .01); s.cue('metal', F.groan(r, .9, (48, 36, 42)), 'pinned'); s.put('water', F.torrent(1.2, r, [.3, .8, 1, .9]), 38.95, -3, .1, 5); breaths(s, 39.1, b, .85, -4.5, 1., 0, 'tr'); return s
def wall():
    s = Scene(SH['wall'][0], SH['face'][1], fout=.10); a = SH['wall'][0]; r = seed('wall'); n = 3.4; t = tv(n); x = F.even(F.shape(n, r, (22, 0), (48, 0), (75, -8), (160, -26), w=.9)); s.cue('wave', x * (np.sin(np.pi * np.clip(t / n, 0, 1)) ** 1.2)[:, None], 'wall_take'); breaths(s, SH['face'][0] + .05, SH['face'][1], .78, -1.5, 1., 0, 'fa'); s.put('metal', F.groan(r, 1.5, (34, 52, 40)), 43.25, -4, -.2, 3); s.put('water', F.pour_off(2., r, [.8, 1, .7, .9, 1]), 43.1, -4.5, 0, 2)
    for k, t_ in enumerate((43.45, 44.2, 44.62)): s.put('water', F.wade(seed('fs', k), 1.1, 1.), t_, -2, (-.4, .4)[k % 2], 2)
    return s
def wheel():
    s = Scene(*SH['wheel'], fout=.3); r = seed('wh'); a, b = SH['wheel']; s.cue('metal', latch(r, 120, 1., 1.6), 'unfold'); s.cue('metal', lp(hydra(r, .85), 2600, 1), 'unfold', .03); s.cue('water', F.seaimpact(seed('ufw'), 1.1, [(0, .7), (.11, 1.), (.17, .8)], .7), 'unfold', .03, -2.)
    for k, dt in enumerate((.17, .36, .52, .70)): s.cue('metal', F.big_plate(seed('uf', k), 92 + 14 * k, .9, .12), 'unfold', dt, -1.5)
    s.put('metal', F.machine_step(r), a + .02, -1, .1, 6); d = b + .3 - EV['spin'] + .15; s.cue('water', F.paddles(d, r, [2, 7, 15, 11, 8, 10, 12], [.5, 1, .7, .9, 1, 1, 1]), 'spin'); s.cue('metal', F.groan(r, .6, (50, 88, 120), rough=.8), 'spin', -.1, -3); s.cue('water', F.seaimpact(r, 1.2, [(0, 1.)], .8), 'spin', .15, -1); return s
def race():
    s = Scene(*SH['race'], fout=.12); r = seed('race'); a, b = SH['race']; d = b - a + .15; s.cue('water', F.paddles(d, r, [11.5, 12.5, 13, 13.5], [1, .9, 1, 1]), 'race', 0, 0, .8); s.cue('water', F.torrent(d, r, [.7, .8, .9, 1]), 'race', 0, -4); x = F.wade(r, 1.4, 1.); s.put('water', x, a + .75, -1, .7, 6); w = whoosh(r, 1.1, .5, (300, 1100, 350), 1.3, -.8); s.put('water', w, a + .3, -2, 0, 8); s.cue('metal', F.groan(r, d, (60, 66, 58, 70), rough=.9), 'race', 0, -6); return s
def lift():
    s = Scene(*SH['lift'], fout=.10); r = seed('lift'); a, b = SH['lift']; t = EV['arrive']; s.cue('water', F.paddles(t - a + .35, r, [12, 9, 5, 2], [1, .9, .8, .3]), 'brake'); s.cue('metal', F.tear(r, .5), 'brake', .15, -2); s.cue('water', F.seaimpact(r, 1.3, [(0, 1.), (.13, .5)], .9), 'brake', t - a, 0); s.cue('metal', F.machine_step(r), 'brake', t - a, -1)
    s.cue('metal', lp(hydra(r, .55), 2200, 1), 'throw', -.35, -2); s.cue('metal', F.tear(seed('t2'), .55), 'throw', -.10); s.cue('water', F.pour_off(1.2, r, [.3, 1, .6, .4], 700), 'throw', .05, -1); s.cue('air', whoosh(r, .7, .6, (90, 260, 130), 1.4, -.6), 'throw', .08, -1); s.cue('metal', F.big_plate(seed('s2'), 54, 1.6, .22), 'slab2', 0, -1); s.cue('water', F.seaimpact(seed('s3'), 1.6, [(0, 1.), (.2, .5)]), 'slab2')
    s.cue('metal', lp(hydra(seed('h2'), .75), 2000, 1), 'scoop', -.1, 0); s.cue('water', F.pour_off(1.1, r, [.2, 1, .8, .5]), 'scoop', .1, 1); s.cue('metal', F.machine_step(seed('m9')), 'scoop', .55, 1); return s
def window2():
    s = Scene(*SH['window2'], 'cab', fout=.08); r = seed('w2'); a, b = SH['window2']; s.cue('water', lp(F.paddles(b - a + .1, r, [7, 7.4], [.8, 1]), 520, 2), 'plume'); s.put('metal', F.alarm(b - a + .1, seed('al2')), a, -3, .3, 3); breaths(s, a + .05, b, .8, -3.5, 1., -.1, 'w2'); s.put('metal', latch(r, 330, .8, .7), a + .38, -2, -.4, 1); s.put('metal', F.groan(r, 1.1, (30, 48, 39)), a + .1, -2, 0, 4); return s
def carry():
    s = Scene(*SH['carry'], fout=.10); r = seed('ca'); a, b = SH['carry']; d = b - a + .15; x = F.torrent(d, r, [.35, .45, .6, .8, 1]); s.put('water', x, a, -1.5, 0, 9, .8)
    feet(s, 'carry', 'robot', a + .10, b, .335, 2.8, .0, 8, jit=.03, v=1.1); s.put('metal', F.groan(r, 2.2, (38, 60, 48, 66)), a + .8, -4, .1, 12); s.put('water', F.pour_off(d, r, [.5, .6, .8, 1]), a, -3.5, 0, 7); return s
def dash():
    s = Scene(*SH['dash'], fout=.10); r = seed('da'); a, b = SH['dash']; s.put('water', F.paddles(b - a + .1, r, [8.5, 9, 9.5], [.7, .8, .8]), a, -7, .3, 180); n = 2.6; t = tv(n); s.put('wave', F.even(F.shape(n, r, (24, 0), (55, 0), (90, -9), (200, -26), w=.9)) * (.25 + .75 * np.sin(np.pi * t / n))[:, None], a, 0, 0, 800); return s
def hatch2():
    s = Scene(*SH['hatch2'], fout=.10); r = seed('h2'); a, b = SH['hatch2']; feet(s, 'hatch2', 'robot', a + .08, EV['arriveShip'] - .1, .32, 2., .45, 6, v=1.1); s.cue('water', F.seaimpact(r, 1.4, [(0, 1.), (.15, .5)], .9), 'arrive'); s.cue('metal', F.big_plate(r, 77, 1.3, .16), 'arrive', .06, -1)
    for k, dt in enumerate((.22, .43, .60)): s.cue('metal', F.big_plate(seed('rp', k), 88 + 9 * k, .8, .10, soft=600), 'arrive', dt, -2)
    s.cue('metal', lp(hydra(r, .6), 2200, 1), 'shove', -.35, -2); s.cue('metal', F.big_plate(seed('sv'), 104, 1., .13), 'shove'); s.cue('metal', thud(r, 74, .07, 1.3, 600), 'shove', .0, 0)
    for k, dt in enumerate((.17, .33, .47, .62, .80)): s.cue('metal', lp(plate(seed('hb', k), 165 + 12 * k, .8, .035, .3, .8, .9), 2200, 1), 'shove', dt, -3.5)
    s.cue('water', F.pour_off(1.3, r, [.3, 1, .7, .5]), 'shove', .1, -1.5); s.put('metal', F.groan(r, 1.6, (28, 41, 33)), a + .4, -3, -.2, 5); return s
def look():
    s = Scene(SH['look'][0], SH['taken'][1], 'lock', fout=.10); r = seed('look'); a = SH['look'][0]; b = SH['taken'][1]; breaths(s, a + .1, EV['lookUp'] + .2, .9, -4., .9, -.1, 'lo'); s.put('air', F.breath(r, .7, .9, .9, .35), EV['lookUp'] + .25, -3., -.1, 1); s.put('water', F.wade(r, 1.1, 1.), EV['lookUp'] - .1, -3, -.15, 3); s.put('metal', F.groan(r, 1.7, (24, 33, 47)), a + .6, -2.5, .2, 5)
    s.cue('metal', plate(r, 210, .7, .03, .3, .8, .8), 'sill'); s.cue('metal', F.groan(r, .6, (70, 52, 44), rough=1.), 'sill', .1, 0); s.cue('water', F.seaimpact(r, 2., [(0, 1.), (.18, .8), (.5, .6)], 1.2), 'swept'); s.cue('water', F.torrent(1.9, r, [.1, .5, 1, 1, .9, 1]), 'swept', -.55, -1.); s.cue('metal', F.big_plate(r, 58, 1.2, .2), 'swept', .03, -2.5); s.cue('water', F.seaimpact(seed('sillw'), 1.1, [(0, 1.), (.22, .8)], .9), 'swept', .36, -1.5); s.cue('metal', lp(hydra(r, .85), 2300, 1), 'hatch_up'); return s
def hit():
    s = Scene(*SH['hit'], fout=.12, pre=.0); r = seed('hit'); a, b = SH['hit']; x = F.seaimpact(r, 3.0, [(0, 1.), (.10, .7), (.33, .75), (.72, .6), (1.15, .5)], 1.7); s.cue('water', x, 'hit'); s.cue('metal', F.big_plate(r, 37, 2.6, .40, 44, 1800, 380), 'hit_hull'); s.cue('metal', thud(r, 31, .28, 1.8, 170), 'hit_hull', -.05, 1.); s.cue('water', F.torrent(2.6, r, [.2, .9, 1, .9, .8, .8, .7]), 'hit', 0, -4)
    s.cue('metal', F.groan(r, 1.7, (28, 46, 34, 52), (41, 66, 102, 149, 221, 330, 510), .8, .16), 'heel'); d = .5; u = tv(d); s.put('wave', F.shape(d, r, (25, -4), (60, 0), (300, -3), (1200, -12), (4000, -26)) * ((u / d) ** 2.2)[:, None], EV['hit'] - d + .01, 1.5, 0, 60, .2); return s
def flood():
    s = Scene(*SH['flood'], 'lock', fout=.10); r = seed('fl'); a, b = SH['flood']; S_ = EV['slam']; d = b - a + .2; x = F.torrent(d, r, np.interp(np.linspace(0, d, 80), [0, .06, .4, S_ - a - .25, S_ - a, S_ - a + .05, d], [.7, 1, .95, 1, .8, .30, .20])); s.cue('water', x, 'jet_water', 0, 0, .6); s.cue('water', F.wade(r, 2.2, 1.2), 'body_hit'); s.cue('metal', F.big_plate(r, 96, 1., .12), 'body_hit', .13, -1); s.cue('metal', lp(hydra(r, S_ - a - .1), 2400, 1), 'jet_water', .1, -5)
    s.cue('metal', F.slam(r, 52), 'slam'); s.cue('metal', F.ratchet(r, .34, 7), 'lock'); s.cue('metal', clunk(seed('lk')), 'lock', .40, 0); s.cue('water', F.pour_off(.9, r, [1, .7, .5, .4]), 'slam', .05, -4.5); s.put('metal', F.groan(r, 1.3, (30, 44)), a + .1, -3, 0, 4); return s
def climb():
    """from far away and through the hull at once: weight, and over it the ship cutting the slope and the wind that grows with the height, so the ear never loses the top"""
    s = Scene(*SH['climb'], fout=.12); r = seed('cl'); a, b = SH['climb']; d = b - a + .3; low = lambda x, f=420: lp(x, f, 2)
    for k, (t, L, f, g, p) in enumerate(((.15, 2.2, (22, 34, 27, 38), 0., -.2), (1.9, 1.8, (30, 45, 36), -.5, .15), (3.3, 2.1, (26, 41, 58, 44), 1., -.05), (4.9, 1.7, (36, 52, 70), 1.8, .1))): s.put('metal', low(F.groan(seed('cg', k), L, f, (36, 57, 83, 121, 176, 252, 360), .6, .22)), a + t, g - 2, p, 4)
    for k, t in enumerate((1.25, 2.95, 4.5, 5.55)): s.put('metal', low(F.big_plate(seed('cb', k), 34 + 3 * k, 1.8, .34, 26, 500, 200), 300), a + t, -1 + .5 * k, (-.3, .3)[k % 2], 4)
    s.put('water', lp(F.torrent(d, seed('ct'), [1., .9, .8, .85, .75, .8, .9, 1.]), 6500, 1), a, 5., .1, 5, .8); s.put('air', F.gale(d, seed('cw'), [.35, .45, .6, .8, 1.], .25, bright=2.), a, 1.5, -.1, 4, .8)
    return s
def hull():
    s = Scene(*SH['hull']); r = seed('hu'); a, b = SH['hull']; d = b - a + .2; s.cue('water', F.torrent(d, r, [.8, 1, .7, .9, 1, .8]), 'hull_spray', 0, 0, .8)
    for k, t in enumerate((.18, .62, 1.05, 1.5)): s.cue('water', F.seaimpact(seed('hs', k), 1.1, [(0, 1.)], .9), 'hull_spray', t, 1. - (k % 2)); s.cue('metal', F.big_plate(seed('hp', k), 45 + 6 * k, 1.2, .2, soft=300), 'hull_spray', t + .01, -1.)
    s.put('metal', F.groan(r, 1.7, (40, 62, 48)), a + .1, 0, .1, 3); return s
def tumble():
    s = Scene(*SH['tumble'], 'cab'); r = seed('tu'); a, b = SH['tumble']; s.put('metal', F.alarm(b - a + .1, seed('al3')), a, -4, .3, 3); s.cue('metal', F.big_plate(r, 43, 1.8, .3, soft=350), 'tumble', .25); s.cue('metal', F.big_plate(seed('t5'), 50, 1.5, .3, soft=350), 'tumble', 1.12, .5); q = seed('junk')
    for k, t in enumerate(np.sort(q.uniform(.1, 1.75, 13))): z = seed('jk', k); s.put('metal', lp(plate(z, z.uniform(140, 420), 1., .03, .3, 1., .8) if k % 3 else np.pad(thud(z, z.uniform(70, 120), .05, 1.2, 800), (0, 10)), 3200, 1), a + t, z.uniform(-5, .5), z.uniform(-.8, .8), 1.5)
    breaths(s, a + .05, b, .7, -3, 1., -.1, 'tu'); s.put('metal', F.groan(r, 1.8, (34, 58, 80, 52), rough=.9), a + .05, .5, 0, 3); s.put('water', lp(F.torrent(b - a + .1, r, [.7, 1, .8, 1]), 600, 1), a, -1.5, 0, 3); return s
def crest():
    s = Scene(*SH['crest'], fout=.15); r = seed('cr'); a, b = SH['crest']; s.cue('water', F.seaimpact(r, 2.2, [(0, 1.), (.2, .6)], 1.3), 'break_top'); s.cue('water', F.pour_off(2.2, r, [.4, 1, .9, .6, .4, .3], 700, .02), 'break_top', .15, -1.5); s.cue('metal', F.groan(r, 1.5, (46, 30, 24, 40), (38, 61, 95, 140, 205, 310), .7, .2), 'tips', -.25, 1); s.cue('water', F.seaimpact(seed('cr2'), 1.5, [(0, 1.)], 1.4), 'tips', .85, .5); s.cue('metal', F.big_plate(r, 40, 1.7, .3, soft=320), 'tips', .86, 1); s.put('water', F.torrent(1.7, r, [.8, 1, .9, .7]), a, -5, 0, 40); return s
def slide():
    s = Scene(*SH['slide'], fout=.3); r = seed('sl'); a, b = SH['slide']; d = b - a + .4; s.cue('water', F.torrent(d, r, [.45, .6, .8, .95, 1]), 'slide', 0, 0, .8)
    for k, t in enumerate(np.cumsum([.2, .46, .40, .34, .29, .25, .22, .2, .18, .17])): s.cue('water', F.seaimpact(seed('sk', k), .9, [(0, 1.)], .7), 'slide', t, -1. + .1 * k); s.cue('metal', F.big_plate(seed('sm', k), 58, .8, .1, soft=300), 'slide', t, -4)
    s.cue('air', F.jet(b + .4 - EV['engines'], r, [.05, .55, .8, .9, 1, 1], ((0, .004), (1, .006)), 1.), 'engines'); return s
def fog():
    s = Scene(*SH['fog'], fout=.3); r = seed('fog'); a, b = SH['fog']; d = b - a + .4; s.put('air', F.jet(d, r, [1, .7, .45, .32, .28, .25], ((0, .005), (1, .005)), 0.), a, -4, .1, 25, .8); s.put('water', F.torrent(d, r, [.9, .6, .4, .3, .22]), a, -5, 0, 6); s.put('water', F.pour_off(d, r, [1, .8, .7, .5, .4], 420), a, -6, -.1, 4)
    for k, (t, g) in enumerate(((.45, -2), (1.55, -3), (2.5, -3))): s.put('metal', F.groan(seed('fg', k), 1.5, (26, 36, 24), (36, 58, 90, 133, 198), .6, .25), a + t, g, (-.2, .2)[k % 2], 6)
    for k in range(9): z = seed('dr', k); s.put('water', lp(F.wade(z, .7, .6, False)[:int(.5 * SR)], 1600, 1), a + .8 + 2.2 * z.uniform(), z.uniform(-11, -7), z.uniform(-.7, .7), 4)
    return s
def next_():
    s = Scene(*SH['next'], fout=.1); r = seed('nx'); a = SH['next'][0]; s.b = DUR; s.put('air', F.jet(BLACK - a, r, [.8, .5, .35, .3, .3, .3], ((0, .006), (1, .006)), -2.), a, -6, .02, 130, .8)
    for k, (t, g) in enumerate(((.35, -5), (2.0, -5), (3.35, -4))): s.put('metal', F.groan(seed('ng', k), 1.6, (22, 30, 24), (34, 55, 88, 130, 190), .6, .28), a + t, g, 0, 60)
    n = BLACK - EV['nextSeen']; t = tv(n); x = F.even(F.shape(n, r, (20, -2), (38, 0), (62, -3), (110, -12), (300, -34), w=.95)); s.B['wave'] = np.zeros((s.n, 2)); x = x * (sstep(t, 0, .5) * (.03 + .97 * (t / n) ** 1.3) * (1 - sstep(t, n - .03, n)))[:, None]; i = int((EV['nextSeen'] - s.t0) * SR); s.B['wave'][i:i + len(x)] += x / x.std() * db(-20.5 + CUE['far_next'][3]); return s
# ------------------------------------------------------------------ what never stops: sea, wind, ship, and the wave (dB against the music; wave: plain level of its low part)
BED = {  #        sea   wind  hum | wave: below 60, 60-200, 200-900, above
    'land': (-8, -10, -60, -60, -60, -60, -60), 'hatch': (-17, -20, -5, -60, -60, -60, -60), 'out': (-5, -9, -60, -60, -60, -60, -60), 'aerial': (-12, .5, -60, -60, -60, -60, -60), 'wade': (-5, -10, -60, -60, -60, -60, -60), 'window': (-22, -24, -2.5, -60, -60, -60, -60), 'wreck': (-6, -10, -60, -60, -60, -60, -60),
    'legs': (-7, -11, -60, -34, -60, -60, -60), 'pilot': (-24, -24, -3, -26, -60, -60, -60), 'peaks': (-24, -24, -3.5, -9, -26, -60, -60), 'reveal': (-11, -7, -60, -4, -8, -13, -28), 'shout': (-28, -20, -6, -5, -9, -20, -60), 'run': (-14, -10, -60, -4.5, -6.5, -9, -22), 'grab': (-14, -10, -60, -4.5, -6.5, -9, -22), 'trap': (-14, -10, -60, -4, -6, -8, -20),
    'wall': (-16, -7, -60, -1.5, -3, -4.5, -15), 'face': (-22, -14, -60, -3, -5, -12, -34), 'wheel': (-14, -10, -60, -4, -6, -8, -20), 'race': (-14, -9, -60, -4, -6, -8, -18), 'lift': (-14, -9, -60, -3.5, -5, -7, -18), 'window2': (-28, -20, -6, -2.5, -4.5, -15, -60), 'carry': (-16, -9, -60, -2.5, -4, -5, -14), 'dash': (-18, -7, -60, -1.5, -2, -2.5, -11),
    'hatch2': (-16, -9, -60, -2.5, -4, -5, -13), 'look': (-14, -10, -10, -1, -2, -3.5, -12), 'taken': (-16, -12, -10, -.5, -1.5, -3, -12), 'hit': (-20, -8, -60, 0, -1, -1.5, -7), 'flood': (-24, -22, -8, -.5, -2.5, -9, -30), 'climb': (-60, -60, -60, -3, -2.5, -11, -60), 'hull': (-20, -5, -60, -1, -2, -3, -8), 'tumble': (-24, -16, -6, -.5, -2.5, -8, -28),
    'crest': (-20, -4, -60, -4, -5, -5.5, -11), 'slide': (-20, -6, -60, -4, -6, -6, -11), 'fog': (-10, -8, -60, -4, -7, -11, -21), 'next': (-9, -10, -60, -8, -18, -32, -60)}
GROW = {'peaks': ((0, -14), (.5, -5), (1, 0)), 'reveal': ((0, -7), (.35, -4), (.86, 0), (1, 0)), 'look': ((0, -2.5), (1, 0)), 'dash': ((0, -2), (1, 0)), 'crest': ((0, 0), (1, -1)), 'slide': ((0, 0), (1, -2)), 'fog': ((0, 2), (1, -4)), 'next': ((0, 0), (1, 0)), 'hatch': ((0, 0), (1, 0))}
def beds(which):
    def f():
        n = int(round(DUR * SR)); t = np.arange(n) / SR; r = seed('bed', which); col = dict(sea=0, wind=1, hum=2, w1=3, w2=4, w3=5, w4=6)[which]; g = np.zeros(n)
        for i, (k, a, b) in enumerate(SHOTS):       # equal-power cross-fades of 90 ms at every cut
            v = BED[k][col]
            if v <= -60: continue
            e = db(v) * db(np.interp(t, [a + (b - a) * u for u, _ in GROW.get(k, ((0, 0), (1, 0)))], [q for _, q in GROW.get(k, ((0, 0), (1, 0)))]) if col >= 3 else 0.); m = (sstep(t, a - .045, a + .045) if i else 1) * (1 - sstep(t, b - .045, b + .045) if i < len(SHOTS) - 1 else 1); g += (e ** 2) * m
        if which in ('sea', 'wind'): a, b = EV['hatchOpen'], EV['hatchDown']; g *= db(np.interp(t, [SH['hatch'][0], a, b, SH['hatch'][1]], [0, 0, 18, 18]) * ((t > SH['hatch'][0]) & (t < SH['hatch'][1])))
        x = dict(sea=lambda: F.sea_noise(DUR, r), wind=lambda: F.gale(DUR, r), hum=lambda: F.hum(DUR, r), w1=lambda: F.even(F.shape(DUR, r, (18, -8), (27, 0), (48, 0), (62, -5), (110, -26), w=.95)), w2=lambda: F.shape(DUR, r, (40, -12), (65, 0), (150, -1), (230, -9), (600, -30), w=.7) * F.turb(n, r, .4, .10)[:, None],
                 w3=lambda: F.shape(DUR, r, (140, -14), (230, 0), (520, -3), (950, -9), (2500, -24), (8000, -50), w=.35) * (F.turb(n, r, .31, .16) * F.turb(n, r, .06, .12))[:, None], w4=lambda: F.shape(DUR, r, (600, -14), (1300, 0), (2600, -4), (5200, -13), (11000, -30), w=.1) * np.stack([F.turb(n, r, .045, .3), F.turb(n, r, .045, .3)], 1))[which]()[:n]
        ins = np.zeros(n)                            # inside the ship the hull takes the top away
        for k, a, b in SHOTS:
            if k in IN: ins += sstep(t, a - .045, a + .045) * (1 - sstep(t, b - .045, b + .045))
        if which == 'wind': hi = np.clip(ins + sstep(t, *[SH['aerial'][0] + q for q in (-.05, .05)]) * (1 - sstep(t, *[SH['aerial'][1] + q for q in (-.05, .05)])), 0, 1)[:, None]; x = x * (1 - hi) + lp(x, 480, 1) * hi * 1.2
        ref = 10 ** ((Y.kweight(x[10 * SR:30 * SR]) ** 2).sum(1).mean() * 0 + (-.691 + 10 * np.log10((Y.kweight(x[10 * SR:30 * SR]) ** 2).sum(1).mean())) / 20) if col not in (3,) else np.sqrt((x ** 2).mean()) * 1.0
        x = x / ref * (np.sqrt(g) * db(road(t)) * (1 - sstep(t, BLACK - .02, BLACK + .05)))[:, None]; return {('water' if which == 'sea' else 'air' if col < 3 else 'wave'): x}
    return f
SCENES = dict({'bed_' + k: beds(k) for k in ('sea', 'wind', 'hum', 'w1', 'w2', 'w3', 'w4')}, land=land, hatch=hatch, out=out, wade=wade_, window=window, wreck=wreck, legs=legs, pilot=pilot, reveal=reveal, shout=shout, run=run, grab=grab, wall=wall, wheel=wheel, race=race, lift=lift, window2=window2, carry=carry, dash=dash, hatch2=hatch2, look=look, hit=hit, flood=flood, climb=climb, hull=hull, tumble=tumble, crest=crest, slide=slide, fog=fog, next=next_)
def render(name): x = SCENES[name](); return x.done() if isinstance(x, Scene) else x
