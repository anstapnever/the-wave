<p align="center">
  <img src="docs/stills/hero.jpg" alt="The Wave: a small robot carries a felt astronaut to a tiny ship, a wall of water behind them">
</p>

<h1 align="center">THE WAVE</h1>

<p align="center">
  A tiny ship against a wave 1.2 km high, a whole film in three.js.<br>
  Every drop of water, every plate of the ship and every sound is code, without video or image models.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/made_with-Opus_5.6-D97757?style=for-the-badge" alt="Made with Opus 5.6">
  <img src="https://img.shields.io/badge/three.js-r170-3b4a52?style=for-the-badge&logo=threedotjs&logoColor=white" alt="three.js r170">
  <img src="https://img.shields.io/badge/water-simulated-4f6b6b?style=for-the-badge" alt="Simulated water">
  <img src="https://img.shields.io/badge/frames-2310-8a7f70?style=for-the-badge" alt="2310 frames">
</p>

<p align="center">
  <b><a href="PROMPT.md">The prompt</a></b> ·
  <a href="film/the-wave.mp4">Watch the film</a> ·
  <a href="docs/MAKING.md">How it was made</a> ·
  <a href="#use-the-prompt">Use the prompt</a> ·
  <a href="#run-it">Run it</a>
</p>

---

<p align="center"><img src="docs/preview.webp" alt="Preview of the film" width="100%"></p>

## The scene

| | |
|---|---|
| ![The landing](docs/stills/land.jpg) | ![The walk](docs/stills/wade.jpg) |
| A ship lands on a sea that is only knee deep. | Three of them go out to look for an old wreck. |
| ![The mountains](docs/stills/peaks.jpg) | ![The reveal](docs/stills/wall.jpg) |
| The pilot sees mountains. They are getting taller. | They are not mountains. |
| ![The trap](docs/stills/face.jpg) | ![The wheel](docs/stills/lift.jpg) |
| The hero is pinned under a rack. | The robot turns into a wheel and comes back for them. |
| ![The crest](docs/stills/crest.jpg) | ![The next one](docs/stills/next.jpg) |
| The ship rides the wave over the top. | And then there is the next one. |

## Use the prompt

1. Install [Node](https://nodejs.org/), [Python](https://www.python.org/), Chrome and [ffmpeg](https://ffmpeg.org/).
2. Open Opus 5.6 in Claude Code in an empty folder.
3. Paste **[PROMPT.md](PROMPT.md)**.

For another scene, change four parts of the prompt: **THE SCENE**, **THE ACTORS**, **THE PLACE** and **THE SHOTS**. The rest is about water, light,
camera, weight, sound and checks, and it works for any scene. You will get your own version of the film, not a copy of this one frame by frame.

## How it works

| Part | How it is made |
|---|---|
| The camera | every frame is the average of 96 exposures, each with its own moment, lens point, sun point and sky direction ([`engine.js`](src/engine.js)) |
| The sea | an ocean spectrum turned into waves by FFT on the GPU, on a sheet of 1.5 million points ([`fft.js`](src/fft.js), [`sea.js`](src/sea.js)) |
| The wave | one 1.2 km solitary wave, the same formula for the surface, the ship and the camera ([`wave.js`](src/wave.js)) |
| The shallow | shallow-water equations, 1024 x 1024 cells, pushed by boots, floats and blades ([`swe.js`](src/swe.js)) |
| The splashes | crowns, sheets, drops and mist, born from real contacts ([`splash`](src/splash)) |
| The crew | fur in shells, quilted suits, glass helmets with breath and drops ([`crew`](src/crew)) |
| The robot | a barrel of steel staves that opens into a paddle wheel ([`robot`](src/robot)) |
| The ship and the wreck | plates, tiles, cables, a full airlock and cockpit ([`ship`](src/ship), [`cabin`](src/cabin), [`wreck`](src/wreck)) |
| The sound | a pipe organ built pipe by pipe, strings, a clock, sea, steel and jets, synthesized with numpy ([`audio`](audio)) |

Everything is a pure function of time, so frames render in any order, and the render can stop and go on.

**Numbers:** 35 shots, 2310 frames at 24 fps, 1920x1080, about 75 minutes of rendering on one RTX 3060 Ti.

## Run it

You need Python 3.11+, Node, Chrome, ffmpeg and a GPU.

```bash
pip install -r requirements.txt
python make.py --draft
python make.py
```

The first command makes a small quick version. The second one makes the full film in `out/the-wave.mp4`.

## Credits

An homage to a famous science fiction scene. The order of events follows it; the ship, the robot, the characters, the music and
the sound are original, and no frames, models or music are taken from any film. Surface scans: [Poly Haven](https://polyhaven.com/), CC0.
