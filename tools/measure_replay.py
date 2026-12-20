"""Measure animation accuracy of site/index.html headlessly (see tools/measure.js for the metrics).

    python3 tools/measure_replay.py [label]      # prints JSON; appends to screenshots/metrics.jsonl
Needs three r128 in vendor/package and Playwright + Chromium, like tools/test_assets.py.
"""
import asyncio, subprocess, time, os, json, sys
from playwright.async_api import async_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.environ.get('THREE_DIR', os.path.join(ROOT, 'vendor', 'package'))
MAP = {'three.min.js': '/build/three.min.js', 'OrbitControls.js': '/examples/js/controls/OrbitControls.js',
       'GLTFLoader.js': '/examples/js/loaders/GLTFLoader.js', 'SkeletonUtils.js': '/examples/js/utils/SkeletonUtils.js',
       'RoomEnvironment.js': '/examples/js/environments/RoomEnvironment.js', 'Reflector.js': '/examples/js/objects/Reflector.js'}


async def main(label):
    srv = subprocess.Popen(['python3', '-m', 'http.server', '8771', '-d', os.environ.get('SITE_DIR', os.path.join(ROOT, 'site'))],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)
    try:
        async with async_playwright() as p:
            exe = os.environ.get('CHROME') or ('/opt/pw-browsers/chromium' if os.path.exists('/opt/pw-browsers/chromium') else None)
            b = await p.chromium.launch(**({'executable_path': exe} if exe else {}), args=['--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
            pg = await b.new_page(viewport={'width': 640, 'height': 400})
            errs = []
            pg.on('pageerror', lambda e: errs.append(str(e)))

            async def route(r):
                u = r.request.url
                if 'three@0.128.0/' in u:     # any three r128 file the page loads, from the local copy
                    return await r.fulfill(path=V + '/' + u.split('three@0.128.0/')[1], content_type='text/javascript')
                for k, v in MAP.items():
                    if u.endswith(k):
                        return await r.fulfill(path=V + v, content_type='text/javascript')
                if 'fonts.g' in u:
                    return await r.fulfill(body='', content_type='text/css')
                await r.continue_()
            await pg.route('**/*', route)
            await pg.goto('http://localhost:8771/index.html')
            await pg.wait_for_function('window.REPLAY && window.REPLAY.N > 0', timeout=300000)
            await pg.evaluate('REPLAY.setPlay(false)')
            await pg.add_script_tag(path=os.path.join(ROOT, 'tools', 'measure.js'))
            if os.environ.get('EXTRA_JS'):
                await pg.add_script_tag(path=os.environ['EXTRA_JS'])
                print(json.dumps(await pg.evaluate(os.environ['EXTRA_EVAL'])))
                return
            segs = await pg.evaluate('REPLAY.meta.shots.filter((s, k) => k % 10 === 0).slice(0, 12).map(s => Math.max(0, s.f - 250))')
            res = await pg.evaluate(f'MEASURE({json.dumps(segs)}, 15)')
            res.update(await pg.evaluate('MEASURE_REL()'))
            res['label'] = label
            res['errors'] = errs
            print(json.dumps(res))
            with open(os.path.join(ROOT, 'screenshots', 'metrics.jsonl'), 'a') as f:
                f.write(json.dumps(res) + '\n')
            await b.close()
    finally:
        srv.terminate()

asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else 'run'))
