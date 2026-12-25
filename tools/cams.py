"""many cameras in one page: python tools/cams.py out_prefix w h n query 't|x,y,z|lx,ly,lz|fov|focus|ap' ..."""
import sys, os, base64, threading; sys.path.insert(0, os.path.dirname(__file__))
from shot import serve, ROOT; from playwright.sync_api import sync_playwright
o, w, h, n, q = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
port = serve()
with sync_playwright() as p:
    b = p.chromium.launch_persistent_context(str(ROOT / 'tmp/chrome' / os.environ.get('PROF', 'a')), channel='chrome', headless=True, args=['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist', '--disable-frame-rate-limit', '--disable-gpu-watchdog', '--disable-gpu-process-crash-limit'])
    pg = b.new_page(); pg.on('pageerror', lambda e: print('js error', str(e)[:600])); pg.goto(f'http://127.0.0.1:{port}/page.html?film=film&{q}'); pg.wait_for_function('window.READY||window.FAIL', timeout=100000); f = pg.evaluate('window.FAIL||""')
    if f: print(f[:900]); sys.exit()
    for i, s in enumerate(sys.argv[6:]):
        v = s.split('|'); fl = lambda x: [float(a) for a in x.split(',')]
        c = None if len(v) < 3 else {'pos': fl(v[1]), 'look': fl(v[2]), **({'fov': float(v[3])} if len(v) > 3 else {}), **({'focus': float(v[4])} if len(v) > 4 else {}), **({'ap': float(v[5])} if len(v) > 5 else {})}
        d = pg.evaluate("async([t,w,h,n,c])=>{window.CAM=c;const k=await film.frame(t,w,h,n);return k.toDataURL('image/jpeg',.92).split(',')[1]}", [float(v[0]), w, h, n, c]); open(f'{o}{i:02d}.jpg', 'wb').write(base64.b64decode(d))
    if os.environ.get('JS'): print(pg.evaluate(os.environ['JS']))
    b.close()
