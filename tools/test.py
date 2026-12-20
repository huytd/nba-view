import asyncio, subprocess, time
from playwright.async_api import async_playwright

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# three.js r128 for offline testing: npm pack three@0.128.0 && tar xzf three-0.128.0.tgz -C vendor/
V = os.environ.get('THREE_DIR', os.path.join(ROOT, 'vendor', 'package'))
OUT = os.environ.get('OUT_DIR', os.path.join(ROOT, 'screenshots'))
CHROME = os.environ.get('CHROME')  # optional path to a Chrome binary
srv = subprocess.Popen(['python3', '-m', 'http.server', '8765', '-d', os.path.join(ROOT, 'site')], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)

async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(**({'executable_path': CHROME} if CHROME else {}), args=['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'])
        pg = await b.new_page(viewport={'width': 1280, 'height': 1100})
        errs = []
        pg.on('console', lambda m: errs.append(m.type + ': ' + m.text) if m.type in ('error', 'warning') else None)
        pg.on('pageerror', lambda e: errs.append('pageerror: ' + str(e)))
        async def route(r):
            u = r.request.url
            if 'three.min.js' in u: await r.fulfill(path=V + '/build/three.min.js', content_type='text/javascript')
            elif 'OrbitControls' in u: await r.fulfill(path=V + '/examples/js/controls/OrbitControls.js', content_type='text/javascript')
            elif 'fonts.g' in u: await r.abort()
            else: await r.continue_()
        await pg.route('**/*', route)
        await pg.goto('http://localhost:8765/index.html')
        await pg.wait_for_selector('#load', state='detached', timeout=60000)
        await pg.wait_for_timeout(2500)
        await pg.screenshot(path=os.path.join(OUT, 's1.png'))
        await pg.click('#shots li:nth-child(6) button')
        await pg.wait_for_timeout(2300)
        await pg.locator('#view').screenshot(path=os.path.join(OUT, 's2.png'))
        await pg.click('[data-cam=overhead]')
        await pg.wait_for_timeout(1500)
        await pg.locator('#view').screenshot(path=os.path.join(OUT, 's3.png'))
        await pg.click('#lineups [data-p]')
        await pg.wait_for_timeout(2000)
        await pg.locator('#view').screenshot(path=os.path.join(OUT, 's4.png'))
        await pg.set_viewport_size({'width': 390, 'height': 900})
        await pg.wait_for_timeout(800)
        await pg.screenshot(path=os.path.join(OUT, 's5.png'), full_page=False)
        print('\n'.join(errs[:20]) or 'no errors')
        print(await pg.inner_text('.board'), '|', await pg.inner_text('#handler'))
        await b.close()

asyncio.run(main())
srv.terminate()
