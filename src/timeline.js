// ONE CLOCK for picture, sound and checks. One clock tick every 1.25 s; every cut sits on a tick or half a tick.
export const TICK = 1.25, FPS = 24;
const S = [
  // id, first tick, last tick, what happens
  ['land',   0,    2,    'the ship comes in flat over a grey sea straight at a low camera, the floats hit: walls of water'],
  ['hatch',  2,    4,    'dark airlock: the hatch falls open, white light, hero and friend stand against it'],
  ['out',    4,    7,    'locked long lens at water height: small ship; robot steps into the sea, friend, then the hero drops in to his shins'],
  ['aerial', 7,    9,    'from very high: the ship is a speck on black silk, sun glitter in one corner'],
  ['wade',   9,    12,   'they walk at us, water thrown by every step, robot behind them, ship behind it'],
  ['window', 12,   13.5, 'over the pilot shoulder through the side window: robot and two people, small, horizon with a grey band'],
  ['wreck',  13.5, 16,   'the robot hauls a bent rib of an old ship out of the water, it streams; hero and friend watch'],
  ['legs',   16,   17.5, 'the hero goes on alone: close on the boots tearing through the water'],
  ['pilot',  17.5, 19.5, 'pilot at the controls, looks to the side window, stops, leans in'],
  ['peaks',  19.5, 21.5, 'his window: the hero tiny at the wreck, behind him mountains on the horizon. They are getting taller'],
  ['reveal', 21.5, 25.5, 'the back of the hero, he straightens; the camera tilts up and up along a wall of water to the ridge in lit clouds'],
  ['shout',  25.5, 26.5, 'the pilot shouts into the radio, hits the alarm'],
  ['run',    26.5, 28.5, 'the hero runs at us through the water to the orange box, the wall behind him'],
  ['grab',   28.5, 30.5, 'he tears the orange recorder out of a metal frame: cables snap, it comes free'],
  ['trap',   30.5, 32,   'the frame tips in the rising current and comes down on him, he is held to the chest'],
  ['wall',   32,   34.5, 'locked wide: orange speck, the ship tiny, the wall takes the frame, foam threads crawl up'],
  ['face',   34.5, 36,   'close on the helmet: the wall climbs in the glass'],
  ['wheel',  36,   38,   'the robot unlocks into two paddle wheels, bites, slips, goes'],
  ['race',   38,   40,   'low, tracking: it tears past the friend towards the wall, water explodes under every blade'],
  ['lift',   40,   42.5, 'it brakes over the hero, throws the frame off, takes him up'],
  ['window2',42.5, 43.5, 'from the cockpit: the pilot, outside a plume of spray coming at the ship'],
  ['carry',  43.5, 46.5, 'the robot runs at us with the hero in its arms, the wall behind them'],
  ['dash',   46.5, 48.5, 'extreme wide: tiny ship, a thread of spray crawling to it, the wall is right behind'],
  ['hatch2', 48.5, 50.5, 'at the hatch the friend waves them on; the robot shoves the hero up the ramp past him'],
  ['look',   50.5, 52,   'the friend turns: only water, threads of foam run together up the wall'],
  ['taken',  52,   53.5, 'from the airlock: he has a hand on the sill, the sea lifts him off his feet and takes him sideways, the hatch comes up'],
  ['hit',    53.5, 55.5, 'outside: the front of the wave runs under the ship, white burst, the ship heels and is lifted'],
  ['flood',  55.5, 57,   'airlock: water shoots through the closing hatch, hits the hero, the lock turns'],
  ['climb',  57,   62,   'ONE long shot: the ship is carried up the face, smaller and smaller, a spark'],
  ['hull',   62,   63.5, 'camera bolted to the hull: spray, the horizon rolls'],
  ['tumble', 63.5, 65,   'cockpit: everything flies, the pilot hangs on the stick'],
  ['crest',  65,   68,   'the ridge against the light: the ship breaks through the top, hangs half over air, tips'],
  ['slide',  68,   70.5, 'down the back of the wave, faster and faster, engines light up, a white track behind'],
  ['fog',    70.5, 73,   'hull camera: the fog opens, the wave walks away'],
  ['next',   73,   77,   'the ship small and alone on the sea; behind it, from horizon to horizon, the next one. Black on the last tick'],
];
export const SHOTS = S.map(([id, a, b, what]) => ({ id, a: a * TICK, b: b * TICK, what }));
export const DUR = SHOTS[SHOTS.length - 1].b, FRAMES = Math.round(DUR * FPS), BLACK = DUR - TICK * .5;
export const shotAt = (t) => SHOTS.find(s => t < s.b - 1e-6) || SHOTS[SHOTS.length - 1];
export const at = (id, u = 0) => { const s = SHOTS.find(q => q.id === id); return s.a + u; };
// events inside the shots, seconds from the start of the film: picture and sound read the same numbers
export const EV = {
  touch: 1.05, settle: 2.3, hatchOpen: at('hatch', .30), hatchDown: at('hatch', 1.20), robotIn: at('out', .55), friendIn: at('out', 1.9), heroIn: at('out', 2.95),
  ribUp: at('wreck', .45), ribFree: at('wreck', 1.35), see: at('pilot', 1.35), turn: at('reveal', .55), tiltA: at('reveal', 1.0), tiltB: at('reveal', 4.3), shout: at('shout', .15), alarm: at('shout', .70),
  grab: at('grab', .55), snap: at('grab', 1.55), tip: at('trap', .25), slab: at('trap', .80), unfold: at('wheel', .30), spin: at('wheel', 1.25), arrive: at('lift', .45), throwSlab: at('lift', 1.10), scoop: at('lift', 2.15),
  arriveShip: at('hatch2', .55), heroIn2: at('hatch2', 1.35), lookUp: at('look', .55), swept: at('taken', .75), slam: at('flood', 1.25), hit: at('hit', .25), over: at('crest', 1.9), engines: at('slide', 1.0), fogOpen: at('fog', 1.1), nextSeen: at('next', 1.0), black: BLACK };
