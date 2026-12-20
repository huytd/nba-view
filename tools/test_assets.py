"""Headless check of the Blender-built assets in three.js r128 (the same version as the replay).

    python3 tools/test_assets.py           # serves site/ on :8766, writes screenshots/assets-*.png

Loads site/preview.html, verifies that every clip in player.glb matches player.json, that
there are no console errors, and takes screenshots: every clip paused at 20/50/80% of its
length, the moving-players demo, and close-ups of a few clips.
"""
import asyncio, subprocess, time, os, json
from playwright.async_api import async_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.environ.get('THREE_DIR', os.path.join(ROOT, 'vendor', 'package'))
OUT = os.environ.get('OUT_DIR', os.path.join(ROOT, 'screenshots'))
os.makedirs(OUT, exist_ok=True)
srv = subprocess.Popen(['python3', '-m', 'http.server', '8766', '-d', os.path.join(ROOT, 'site')],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)
MAP = {'three.min.js': '/build/three.min.js', 'OrbitControls.js': '/examples/js/controls/OrbitControls.js',
       'GLTFLoader.js': '/examples/js/loaders/GLTFLoader.js', 'SkeletonUtils.js': '/examples/js/utils/SkeletonUtils.js',
       'RoomEnvironment.js': '/examples/js/environments/RoomEnvironment.js'}


async def main():
    async with async_playwright() as p:
        exe = os.environ.get('CHROME') or ('/opt/pw-browsers/chromium' if os.path.exists('/opt/pw-browsers/chromium') else None)
        b = await p.chromium.launch(**({'executable_path': exe} if exe else {}), args=['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'])
        pg = await b.new_page(viewport={'width': 1440, 'height': 860})
        errs = []
        pg.on('console', lambda m: errs.append(m.type + ': ' + m.text) if m.type in ('error', 'warning') else None)
        pg.on('pageerror', lambda e: errs.append('pageerror: ' + str(e)))

        async def route(r):
            u = r.request.url
            if 'three@0.128.0/' in u:     # any three r128 file the page loads, from the local copy
                return await r.fulfill(path=V + '/' + u.split('three@0.128.0/')[1], content_type='text/javascript')
            for k, v in MAP.items():
                if u.endswith(k):
                    return await r.fulfill(path=V + v, content_type='text/javascript')
            await r.continue_()
        await pg.route('**/*', route)

        async def shot(q, name, wait=1500):
            await pg.goto(f'http://localhost:8766/preview.html?{q}')
            await pg.wait_for_function('window.READY === true', timeout=180000)
            await pg.wait_for_timeout(wait)
            await pg.screenshot(path=os.path.join(OUT, f'assets-{name}.png'))

        await shot('mode=gallery&f=0.2', 'gallery-20')
        rep = await pg.evaluate('window.REPORT')
        meta = json.load(open(os.path.join(ROOT, 'site', 'assets', 'player.json')))
        bad = [c for c in rep['clips'] if abs(c['duration'] - meta['clips'][c['name']]['duration']) > 0.02]
        print('clips', len(rep['clips']), 'bones', rep['bones'], 'player tris', rep['tris'], 'court tris', rep['courtTris'])
        print('duration mismatches:', bad or 'none')
        await shot('mode=gallery&f=0.5', 'gallery-50')
        await shot('mode=gallery&f=0.8', 'gallery-80')
        await shot('mode=loco', 'loco', wait=6000)
        for c, f in (('jumpshot', 0.42), ('dribble', 0.3), ('layup', 0.5), ('sprint', 0.3), ('rebound', 0.5), ('slide_left', 0.4)):
            await shot(f'mode=clip&clip={c}&f={f}', f'clip-{c}')
        print('\n'.join(errs[:30]) or 'no console errors')
        await b.close()

asyncio.run(main())
srv.terminate()
