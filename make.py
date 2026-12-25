"""THE WAVE: one command from the code to the film.
python make.py            sound, 2310 frames, MP4
python make.py --draft    a small quick version (640x360)
python make.py --only sound|frames|film
Four browsers render at once. Frames that are already on disk are kept, so the render can be stopped and started again."""
import argparse, os, subprocess, sys
os.chdir(os.path.dirname(os.path.abspath(__file__))); PY = sys.executable
A = argparse.ArgumentParser(); A.add_argument('--draft', action='store_true'); A.add_argument('--only'); A.add_argument('--jobs', type=int, default=4); a = A.parse_args()
F = 'frames/draft' if a.draft else 'frames/final'
def run(*c): print('>', *c, flush=True); subprocess.run([str(x) for x in c], check=True)
def want(s): return not a.only or a.only == s
os.makedirs(F, exist_ok=True); os.makedirs('out', exist_ok=True); os.makedirs('tmp', exist_ok=True)
if want('sound') and not os.path.exists('audio/film.wav'): run(PY, 'audio/build.py')
if want('frames'):
    w, h, n = (640, 360, 6) if a.draft else (1920, 1080, 96)
    run(PY, 'tools/par.py', F, w, h, n, a.jobs, 0, 2310)
if want('film'):
    out = 'out/the-wave-draft.mp4' if a.draft else 'out/the-wave.mp4'
    run('ffmpeg', '-y', '-loglevel', 'error', '-framerate', 24, '-i', F + '/f%05d.jpg', '-i', 'audio/film.wav', '-vf', 'scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p', '-c:v', 'libx264', '-preset', 'slow', '-crf', 17, '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv', '-c:a', 'aac', '-b:a', '320k', '-ar', 48000, '-t', 96.25, '-movflags', '+faststart', out); print(out)
