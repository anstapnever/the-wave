# THE WAVE: the prompt

Paste everything below the line into Opus 5.6 in Claude Code. You need Node, Chrome, ffmpeg, Python 3.11+ with `numpy`, `scipy`,
`numba`, `opencv-python` and `playwright`, and a GPU like an RTX 3060 Ti or better.

This is the production brief of the film, cleaned up into one piece. Want another scene? Keep the rules, and replace
**THE SCENE**, **THE ACTORS**, **THE PLACE** and **THE SHOTS**.

---

Make a 96-second film, **THE WAVE**, entirely in code. three.js for the picture, Python for the music and every sound. No video
model, no image model, no 3D models, no audio samples. The only files from outside are free CC0 photo scans of real surfaces
(metal, concrete, linen, leather, gravel, sand) for the micro relief. There is no text in the frame, no voice and no logo.

Do not invent a plot. Take one famous film scene that already works, study it event by event, write it down as plain text on one page, and
redraw it with your own actors and your own designs. The order of events, the rhythm, the camera manner and the logic of every movement
come from the scene. The ship, the robot, the suits and the music are your own. Never copy a frame, a melody or a logo.

Work on your own from start to finish. Do not hurry. Look at your own frames, fix what is weak, then render the final film and check it.

## WHAT TO DELIVER

1. **the-wave.mp4**: 1920x1080, 24 fps, 96.25 s = 2310 frames, H.264, yuv420p, BT.709, AAC 48 kHz.
2. **The source**: one command builds the sound, renders the frames and makes the MP4.
3. All rendered frames stay on disk, so a fix never means rendering the whole film again.

## THE SCENE

A planet where the sea is knee deep and the mountains on the horizon are not mountains.

A lander comes down on a flat grey sea. Three walk out: the hero, a friend and a robot. They look for the wreck of an older ship and its
orange recorder. The hero goes on alone. From the cockpit the pilot sees mountains far behind the hero, and the mountains are getting taller.
The hero straightens up, the camera tilts up, and up, and up: it is a wave more than a kilometre high. The pilot shouts. The hero does
not turn back, tears the recorder out, and a heavy metal rack comes down and pins the hero. The robot opens into a wheel, races through the
water, throws the rack off and carries the hero back. The friend waves them in, turns around, looks up and is too late. The sea takes the friend.
The wave lifts the ship like a toy, carries it up its whole face, throws it over the ridge and lets it slide down the back. Fog, silence of
the engines, a small ship alone on the water. And on the horizon, from edge to edge, the next one.

## THE ACTORS

- **The hero, the friend, the pilot**: blocky felt creatures in warm terracotta (#D97757), one wide soft box for head and body, four short legs,
  two stubby arms. Real fur in shells. Quilted space suits with creases that follow the pose, ribbed joints, rubber boots, and a big clear
  helmet with scratches, breath and drops on the glass. The faces must be readable from far away.
- **The robot**: a barrel of steel staves around a hub. Closed it walks on the staves. Open it is a paddle wheel, and every blade hits the water.
- **The ship**: 16 m long, white ceramic plates with real dirt, black heat tiles, two floats, one hatch with a ramp, four engines.
- **The wreck**: torn hull, ribs, cables that snap, a rack that has weight, one orange box.

## THE PLACE

There is almost nothing here except water. So the water is the main actor, and it gets most of the work.

- **The shallow sea**: 18 cm deep over gravel. Small choppy ripples, never a mirror. You see the bed close by and only sky far away.
- **The front**: a torn white step 1.5 to 2 m high runs ahead of the wave. It hits the friend, pours over the sill, throws the ship up.
- **The wave**: 1.2 km high, no curl, a straight heavy slope with a broken ridge. Threads of foam crawl UP the wall. Mist at the foot, spume
  on the crest, clouds that the crest disappears into.
- **The light**: low soft sun behind thin clouds, warm milky sky, cold colourless water. Very dark cabin, windows burnt out.
- One scale: 1 unit = 1 m. The wave, the ship and the boots stand in the same world.

## THE SHOTS

One clock tick every 1.25 s. Every cut sits on a tick or half a tick.

| time | shot |
|---|---|
| 0.0 - 2.5 | **The landing.** The ship comes in flat, straight at a low camera. The floats hit: two walls of water. |
| 2.5 - 5.0 | **The hatch.** Black airlock. The hatch falls open, white light, two figures against it. |
| 5.0 - 8.8 | **Out.** Locked long lens at water height. Robot, friend, hero step into the sea one after another. |
| 8.8 - 11.3 | **From above.** The ship is a speck on black silk. |
| 11.3 - 15.0 | **The walk.** They come at us, every step throws water. |
| 15.0 - 20.0 | **The wreck.** Seen by the pilot, then close: the robot hauls a bent rib out, water streams off it. |
| 20.0 - 21.9 | **Alone.** Boots tear through the water. |
| 21.9 - 26.9 | **The mountains.** The pilot looks, stops, leans in. In the window: the hero, tiny, and mountains that grow. |
| 26.9 - 31.9 | **The reveal.** The back of the hero. The camera tilts up along a wall of water until it finds the ridge. |
| 31.9 - 40.0 | **The mistake.** The pilot shouts, the alarm. The hero runs the wrong way, tears the box out, the rack falls. |
| 40.0 - 45.0 | **The wall.** An orange speck, a tiny ship, and water that fills the frame. Then the same wall in the helmet glass. |
| 45.0 - 53.1 | **The wheel.** The robot opens, bites, slips, goes. It throws the rack off and picks the hero up. |
| 53.1 - 63.1 | **The race.** At us, with the wall behind. Then very wide: a thread of spray crawls to the ship. |
| 63.1 - 66.9 | **Too late.** The friend turns, looks up. The sea lifts the friend off the sill and takes them sideways. |
| 66.9 - 71.3 | **The hit.** A white burst, the ship heels. Water shoots through the closing hatch. |
| 71.3 - 77.5 | **The climb.** ONE long shot. The ship is carried up the face, smaller and smaller, a spark. |
| 77.5 - 81.3 | **Inside and outside.** A camera bolted to the hull, then the cockpit where everything flies. |
| 81.3 - 85.0 | **The crest.** The ship breaks through the ridge against the light, hangs over air, tips. |
| 85.0 - 91.3 | **The slide.** Down the back, engines on, a white track. The fog opens. |
| 91.3 - 96.3 | **The next one.** The ship alone. Behind it, from horizon to horizon, another wave. Black. |

## THE PICTURE

- **One film frame is the average of 96 exposures.** Each has its own moment inside the shutter, its own point on the lens, its own sub-pixel offset,
  its own point on the sun and one direction of the sky, with real shadow maps. Motion blur, depth of field, soft shadows and clean edges all come
  from this one honest average.
- The camera stands only where a person, a helicopter or a bolt could hold it. Hand held near people, locked for the wides. It never flies
  for fun. In the locked shots nothing helps the viewer: the size of the wave does all the work.
- The biggest things move the slowest on the screen. That is what makes them big.
- Muted palette: slate, olive, grey teal, cream sky. The felt and the box are the only strong colours.
- Haze carries the scale. A thing 5 km away is almost sky.
- Filmic tone curve, fine grain, a light vignette, no bloom on water.

## THE WATER

- **The open sea**: four bands of an ocean spectrum turned into real waves by an inverse FFT on the GPU, one sheet of 1.5 million points that always
  lies where the camera looks.
- **The wave**: one solitary wave, the same formula in JS and GLSL, so the ship, the camera, the spray and the surface agree to the centimetre.
- **The shallow near the actors is simulated**: shallow-water equations on the GPU, 1024 x 1024 cells, second order. Boots, floats, blades and
  the falling rack push the water, leave wakes and foam, and the ripples come back.
- **Water in the air**: crowns, sheets, ligaments, drops and mist. Every drop is a function of time: born at a real contact, thrown, slowed
  by the air according to its size, gone when it touches the sea.
- **Foam is not a net of lines.** Draw it as what is left between round bubbles of very different sizes, torn by noise into patches. Let it be
  stretched by the current that climbs the face.
- Wet things drip, and they stop dripping slowly.

## THE LAW OF MOVEMENT

- Every action has a visible result. A step moves water. A pull bends metal. A fall makes a crown.
- Nothing big slides in on a line like a boulder. It has a start, weight, overshoot, and water runs off it.
- Weight goes before the move: wind-up, effort, slip, catch, settle.
- Feet and blades do not slide. Steps are driven by distance, not by time.
- Judge motion on strips of consecutive frames, never on one beautiful still.

## SOUND

All synthesized with numpy, no samples. About -17 LUFS, true peak under -1.5 dBTP.

- One piece for a pipe organ, strings and low horns in D minor, 77 bars of one clock tick. It opens like a wedge: one voice, then more, wider,
  lower and higher at the same time. Write your own notes.
- **The tension only rises.** Never a relief, never a sweet or childish sound: no bells, no plucks, no major chord.
- **The level never falls suddenly.** Quiet is made by taking the top away, never by taking the level away. In the long climb everything above
  500 Hz fades, and the organ and the sub stay just as loud.
- The clock ticks under everything.
- Sea, wind, steel, jets, paddle blades, breath: every step and every blade is placed from the same contact list that drives the splashes.
- Check it with numbers: no fall of more than 3 dB within a second anywhere in the film.

## HOW TO BUILD IT

- **One clock.** One file, `timeline.js`, holds the shots and every event. Picture, water, sound and checks all read it.
- **Everything is a pure function of time**, so any frame can be rendered alone and four browsers can render at once.
- **Stand-ins first.** Grey boxes in every shot, the whole film as a strip. Fix the staging there.
- **Write a contract.** Scale, axes, anchors, budgets and rules on one page. Then the ship, the cabin, the suits, the robot, the wreck, the
  splashes and the sound can be built at the same time by agents that never touch the same file.

## CHECKS

- Read the whole scene with the sound off. If one moment is not clear, change the acting, not the sound.
- Test with a script: no jump in the path of any actor or lens, nothing goes through anything, no foot under the bed.
- Water belongs to its shot: a splash may start before the cut, but it is never seen in the shot before.
- Compare the last frame of every shot with the first frame of the next: the same water level, the same sky, the same doors open.
- Let two fresh reviewers look at the draft without any notes: one says what he understood, one hunts for mistakes. Fix, then draft again.
- Strips of consecutive frames for all 35 shots. Then the full draft, twice. Then the final.
- Check the finished file: 2310 frames, 96.25 s, no black or frozen frames before the end, no flicker, loudness, and every sound on its
  frame. Say honestly what you could not check.
