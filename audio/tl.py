"""Times of the film. node reads src/timeline.js (the only truth) once and writes audio/tl.json; everybody imports from here."""
import os, json, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); _js = os.path.abspath(os.path.join(HERE, '..', 'src', 'timeline.js')); _js_url = 'file:///' + _js.replace('\\', '/').replace(' ', '%20'); P = os.path.join(HERE, 'tl.json')
def load():
    if not os.path.exists(P) or os.path.getmtime(P) < os.path.getmtime(_js):
        js = "import(%s).then(m=>process.stdout.write(JSON.stringify({TICK:m.TICK,FPS:m.FPS,SHOTS:m.SHOTS,EV:m.EV,DUR:m.DUR,BLACK:m.BLACK})))" % json.dumps(_js_url)
        s = subprocess.run(['node', '--no-warnings', '--input-type=module', '-e', js], capture_output=True, text=True, check=True, encoding='utf8', creationflags=0x08000000 if os.name == 'nt' else 0).stdout
        q = P + str(os.getpid()); open(q, 'w', encoding='utf8').write(s); os.replace(q, P)
    return json.load(open(P, encoding='utf8'))
J = load(); TICK, DUR, BLACK, EV = J['TICK'], J['DUR'], J['BLACK'], J['EV']
SHOTS = [(s['id'], s['a'], s['b']) for s in J['SHOTS']]; SH = {n: (a, b) for n, a, b in SHOTS}
def shot(t): return next((n for n, a, b in SHOTS if t < b - 1e-6), SHOTS[-1][0])
def steps():
    p = os.path.join(HERE, 'steps.json')
    return sorted(json.load(open(p, encoding='utf8')), key=lambda s: s['t']) if os.path.exists(p) else []
