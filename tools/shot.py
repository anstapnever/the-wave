"""stills:  python tools/shot.py film t1,t2,.. out_prefix [w h n] ;  range: python tools/shot.py film range f0 f1 dir w h n"""
import sys, time, threading, http.server, functools, base64, os, pathlib
from playwright.sync_api import sync_playwright
ROOT = pathlib.Path(__file__).resolve().parent.parent
class Hd(http.server.SimpleHTTPRequestHandler):
    def log_message(s, *a): pass
    def end_headers(s): s.send_header('Cache-Control', 'no-store'); super().end_headers()
Hd.extensions_map['.js'] = 'text/javascript'
def serve():
    s = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Hd, directory=str(ROOT))); threading.Thread(target=s.serve_forever, daemon=True).start(); return s.server_port
def run(film, jobs, w, h, n, q='', quality=.93):
    for _, o in jobs:
        if os.path.exists(o): os.remove(o)
    for k in range(6):  # the graphics card is shared: a refused start or a lost picture is simply tried again
        left = [j for j in jobs if k == 0 or (not os.path.exists(j[1]) or os.path.getsize(j[1]) < 9000)]
        if not left: return
        try:
            if run1(film, left, w, h, n, q, quality): return
        except Exception as e: print('retry', k, str(e)[:200])
        time.sleep(4 + 4 * k)
def run1(film, jobs, w, h, n, q='', quality=.93):
    port = serve(); t0 = time.time()
    with sync_playwright() as p:
        b = p.chromium.launch_persistent_context(str(ROOT / 'tmp/chrome' / os.environ.get('PROF', 'a')), channel='chrome', headless=True, args=['--use-angle=' + os.environ.get('ANGLE_', 'd3d11'), '--enable-gpu', '--ignore-gpu-blocklist', '--disable-frame-rate-limit', '--disable-domain-blocking-for-3d-apis', '--disable-gpu-process-crash-limit', '--disable-gpu-watchdog', '--gpu-program-cache-size-kb=524288', '--gpu-disk-cache-size-kb=1048576'])
        pg = b.new_page(); bad = []
        pg.on('console', lambda m: (print('  js:', m.text[:300]), bad.append(1)) if m.type in ('error',) and '404' not in m.text or m.text.startswith('[') else None); pg.add_init_script("addEventListener('webglcontextlost',e=>console.error('CONTEXT LOST '+performance.now()),true)"); pg.on('pageerror', lambda e: print('  js error:', str(e)[:600]))
        pg.goto(f'http://127.0.0.1:{port}/page.html?film={film}&{q}'); pg.wait_for_function('window.READY||window.FAIL', timeout=600000)
        if any(w in str(pg.evaluate('window.FAIL||""')) for w in ('Failed to fetch', 'NetworkError', 'CONTEXT')): b.close(); raise RuntimeError('page did not load')
        if pg.evaluate('window.FAIL||""'): print(pg.evaluate('window.FAIL')[:900]); b.close(); return True  # a code error: no point in trying again
        print('load', round(time.time() - t0, 1), 's')
        for t, out in jobs:
            t1 = time.time(); os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
            d = pg.evaluate("async([t,w,h,n,ql,png])=>{const c=await film.frame(t,w,h,n);const b=await new Promise(r=>c.toBlob(r,png?'image/png':'image/jpeg',ql));const a=new Uint8Array(await b.arrayBuffer());let s='';for(let i=0;i<a.length;i+=32768)s+=String.fromCharCode.apply(null,a.subarray(i,i+32768));return btoa(s)}", [t, w, h, n, quality, out.endswith('.png')])
            raw = base64.b64decode(d)
            if len(raw) < 9000: raise RuntimeError('black frame ' + out)
            open(out, 'wb').write(raw)
            if len(jobs) < 40: print(out, round(time.time() - t1, 2), 's')
        b.close(); return True
if __name__ == '__main__':
    a = sys.argv
    if a[2] == 'range':
        f0, f1, d, w, h, n = int(a[3]), int(a[4]), a[5], int(a[6]), int(a[7]), int(a[8]); run(a[1], [(f / 24, f'{d}/f{f:05d}.jpg') for f in range(f0, f1) if not os.path.exists(f'{d}/f{f:05d}.jpg') or os.path.getsize(f'{d}/f{f:05d}.jpg') < 9000], w, h, n, a[9] if len(a) > 9 else '', quality=.97)
    else:
        w, h, n = (int(x) for x in a[4:7]) if len(a) > 6 else (960, 540, 16); run(a[1], [(float(t), f'{a[3]}{i:02d}.jpg') for i, t in enumerate(a[2].split(','))], w, h, n, a[7] if len(a) > 7 else '')
