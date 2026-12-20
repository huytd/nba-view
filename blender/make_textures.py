"""Procedural textures for the player and the arena (system Python, Pillow + numpy).

    python3 blender/make_textures.py jersey OUT.png
    python3 blender/make_textures.py court OUTDIR
"""
import sys, os, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FONT_B = '/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf'
if not os.path.exists(FONT_B):
    FONT_B = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
rng = np.random.default_rng(7)


def font(sz):
    return ImageFont.truetype(FONT_B, sz)


FONT_X = '/usr/share/fonts/opentype/inter/InterDisplay-BlackItalic.otf'


def font_x(sz):
    """Heavy italic display face for court wordmarks (falls back to DejaVu Bold)."""
    return ImageFont.truetype(FONT_X if os.path.exists(FONT_X) else FONT_B, sz)


GOLD = (253, 192, 45)
ROYAL = (27, 66, 146)


# ---------------------------------------------------------------------------
def jersey(out, base='#ff7f32', text='#3d8fe6', outline='#ffffff', word='', name='PLAYER', num='00', S=1024):
    """Layout (matches the UVs in build_player.py):
    u 0-0.5 is the front, u 0.5-1 is the back; v=0 (image bottom) is z 3.55 ft (tucked hem),
    v=1 (image top) is z 5.75 ft (above the shoulders). Piping is separate geometry.
    The page redraws this on a canvas per player (texture.flipY = false, as glTF)."""
    im = Image.new('RGB', (S, S), base)
    g = ImageDraw.Draw(im)
    def row(z):   # height in ft -> pixel row
        return (1 - (z - 3.55) / 2.20) * S
    cx = S * 0.25
    if word:
        g.text((cx, row(5.02)), word, font=font(int(S * 0.05)), fill=text, anchor='mm',
               stroke_width=4, stroke_fill=outline)
    g.text((cx, row(4.62)), num, font=font(int(S * 0.15)), fill=text, anchor='mm',
           stroke_width=7, stroke_fill=outline)
    cx = S * 0.75
    g.text((cx, row(5.12)), name, font=font(int(S * 0.045)), fill=text, anchor='mm',
           stroke_width=3, stroke_fill=outline)
    g.text((cx, row(4.58)), num, font=font(int(S * 0.20)), fill=text, anchor='mm',
           stroke_width=8, stroke_fill=outline)
    im.save(out)


def skin(out, S=1024):
    """Skin detail map, multiplied by the skin colour. White except the face, which lives in
    the top-right quadrant (front planar projection, see build_player.py):
    u = 0.75 + 0.25 * x / 0.32, v = 0.5 + 0.5 * (z - 5.66) / 0.96.
    Lips a little darker and redder, nostrils and the mouth corners in shadow, a soft line at
    the upper eyelids. Eyes, brows and hair are geometry."""
    im = Image.new('RGB', (S, S), (255, 255, 255))
    g = ImageDraw.Draw(im)
    def px(x, z):
        return (0.75 + 0.25 * x / 0.32) * S, (1 - (0.5 + 0.5 * (z - 5.66) / 0.96)) * S
    sx = 0.25 / 0.32 * S       # pixels per ft across
    sz = 0.5 / 0.96 * S        # pixels per ft up
    # lips
    for zc, hw, hh in ((5.886, 0.080, 0.022), (5.838, 0.072, 0.026)):
        cx, cy = px(0, zc)
        g.ellipse([cx - hw * sx, cy - hh * sz, cx + hw * sx, cy + hh * sz], fill=(196, 150, 140))
    cx, cy = px(0, 5.861)
    g.line([cx - 0.068 * sx, cy, cx + 0.068 * sx, cy], fill=(120, 85, 75), width=4)
    for s in (-1, 1):
        nx, ny = px(s * 0.035, 5.975)
        g.ellipse([nx - 9, ny - 6, nx + 9, ny + 6], fill=(110, 80, 70))           # nostril
        ex, ey = px(s * 0.088, 6.155)
        g.arc([ex - 0.05 * sx, ey - 10, ex + 0.05 * sx, ey + 22], 200, 340, fill=(150, 120, 110), width=5)   # lid crease
    im = im.filter(ImageFilter.GaussianBlur(2.0))
    im.save(out)


def wood(out, W=4096, Hh=2048):
    """Varnished maple for the 94 x 50 ft playing surface. Boards (2.25 in) run along the length
    (u), in random lengths with staggered end joints; each board has its own honey-to-amber tone,
    long grain streaks and the odd mineral fleck, as a real hardwood court."""
    board = 2.25 / 12 / 50 * Hh                 # board width in px (2.25 in)
    rows = int(math.ceil(Hh / board)) + 1
    img = np.zeros((Hh, W, 3), np.float32)
    light, amber = np.array([0.82, 0.57, 0.32]), np.array([0.73, 0.47, 0.24])
    yy = np.arange(Hh)
    row_of = (yy / board).astype(int)
    xs = np.arange(W, dtype=np.float32)
    for r in range(rows):
        sel = np.nonzero(row_of == r)[0]
        if not len(sel):
            continue
        x = -rng.uniform(0, 300)
        line = np.zeros((W, 3), np.float32)
        while x < W:
            L = rng.uniform(2, 7) / 94 * W
            a, b = x, x + L
            x += L
            i0, i1 = max(0, int(a)), min(W, int(b))
            if i1 <= i0:
                continue
            k = rng.uniform() ** 1.6
            tone = light * (1 - k) + amber * k
            if rng.uniform() < 0.04:
                tone = tone * 0.94                   # the occasional darker board
            tone = tone + rng.normal(0, 0.01, 3)
            u = xs[i0:i1]
            grain = (1 + 0.03 * np.sin(u * rng.uniform(0.012, 0.03) + rng.uniform(0, 6))
                     + 0.015 * np.sin(u * rng.uniform(0.08, 0.16) + rng.uniform(0, 6))
                     + 0.008 * np.sin(u * rng.uniform(0.5, 0.9)))
            seg = tone[None, :] * grain[:, None]
            # mineral flecks: short dark streaks along the grain
            for _ in range(rng.poisson((i1 - i0) / 2500)):
                c0 = rng.integers(i0, i1); c1 = min(i1, c0 + int(rng.uniform(4, 12)))
                seg[c0 - i0:c1 - i0] *= rng.uniform(0.8, 0.9)
            line[i0:i1] = seg
            if i0 > 0:
                line[i0] *= 0.8                      # end joint
        rows_img = np.repeat(line[None], len(sel), 0)
        # each row of pixels across the board: a slight bevel darkening at both edges
        t = (sel - r * board) / board
        rows_img *= (0.94 + 0.06 * np.sin(np.clip(t, 0, 1) * math.pi) ** 0.5)[:, None, None]
        img[sel] = rows_img
        top = int(r * board)
        if 0 <= top < Hh:
            img[top] *= 0.86                         # seam between boards
    img *= (1 + rng.normal(0, 0.012, img.shape)).astype(np.float32)
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    im = im.filter(ImageFilter.GaussianBlur(0.5))
    im.save(out, quality=88)


def crowd(out, W=4096, Hh=2048, rows=16):
    """Seated home crowd seen from the court, one row of the stands per 1/16 of the height
    (see build_court.stands: 140 ft of seating per texture width, about 29 px per ft).
    Real proportions: small heads over shoulders and torsos, hair, caps, the odd raised arm or
    phone screen, empty seats; shirts mostly the home blue and gold."""
    SS = 2
    w, h = W * SS, Hh * SS
    im = Image.new('RGB', (w, h), (14, 17, 30))
    g = ImageDraw.Draw(im)
    rh = h / rows
    seat_px = 1.75 * w / 140                       # a seat is 21 in wide
    shirts = ([(253, 192, 45)] * 5 + [(29, 66, 138)] * 5 + [(242, 242, 242)] * 3 + [(30, 32, 36)] * 3
              + [(110, 116, 128)] * 2 + [(134, 0, 56)] + [(22, 48, 94)] * 2 + [(200, 40, 40)] + [(40, 110, 70)])
    skins = [(230, 184, 150), (207, 155, 116), (168, 113, 76), (122, 74, 48), (87, 52, 33)]
    hairs = [(30, 22, 18), (52, 38, 28), (20, 20, 20), (120, 86, 52), (150, 150, 150), (190, 150, 90)]
    seat_c = (20, 28, 56)

    def shade(c, k):
        return tuple(int(max(0, min(255, v * k))) for v in c)

    for r in range(rows):
        y0 = r * rh
        g.rectangle([0, y0 + rh * 0.86, w, y0 + rh], fill=(24, 26, 36))          # step / riser
        x = rng.uniform(0, seat_px)
        while x < w:
            ww = seat_px * rng.uniform(0.92, 1.08)
            cx = x + ww / 2
            if rng.random() < 0.06:                                               # empty seat
                g.rounded_rectangle([x + ww * 0.1, y0 + rh * 0.45, x + ww * 0.9, y0 + rh * 0.92], ww * 0.12, fill=seat_c)
                x += ww
                continue
            c = shade(shirts[rng.integers(len(shirts))], rng.uniform(0.8, 1.0))
            sk = skins[rng.integers(len(skins))]
            dy = rh * rng.uniform(-0.04, 0.04)                                    # posture
            top = y0 + rh * 0.42 + dy                                             # shoulder line
            # A row of the stands squashes the texture about 0.73x vertically on screen, so
            # shapes are drawn taller than they should look (heads 1.6x as tall as wide).
            hw = ww * rng.uniform(0.19, 0.22)
            hh = hw * 1.6
            raised = rng.random() < 0.05
            if raised:                                                            # an arm up, sleeve and hand
                sx = rng.choice([-1, 1])
                ax = cx + sx * ww * 0.36
                g.rounded_rectangle([ax - ww * 0.09, top - rh * 0.42, ax + ww * 0.09, top + rh * 0.12], ww * 0.08, fill=sk)
                g.rounded_rectangle([ax - ww * 0.11, top - rh * 0.02, ax + ww * 0.11, top + rh * 0.2], ww * 0.09, fill=c)
                g.ellipse([ax - ww * 0.1, top - rh * 0.52, ax + ww * 0.1, top - rh * 0.36], fill=sk)
            g.rounded_rectangle([cx - ww * 0.45, top, cx + ww * 0.45, y0 + rh * 0.96], ww * 0.2, fill=c)
            g.rounded_rectangle([cx - ww * 0.40, top + rh * 0.02, cx + ww * 0.40, top + rh * 0.10], ww * 0.1, fill=shade(c, 1.12))  # lit shoulders
            if rng.random() < 0.10:                                               # a number / print on the shirt
                g.rectangle([cx - ww * 0.1, top + rh * 0.16, cx + ww * 0.1, top + rh * 0.30], fill=(255, 255, 255) if c[0] < 140 else (29, 66, 138))
            # neck and head, sitting into the shoulders
            hy = top - hh * 0.80
            g.rectangle([cx - hw * 0.5, hy + hh * 0.5, cx + hw * 0.5, top + rh * 0.04], fill=shade(sk, 0.82))
            g.ellipse([cx - hw, hy - hh, cx + hw, hy + hh], fill=shade(sk, 0.86))
            g.ellipse([cx - hw * 0.98, hy - hh * 0.98, cx + hw * 0.6, hy + hh * 0.92], fill=sk)    # lit from the court side
            st = rng.random()
            if st < 0.12:                                                         # cap
                cap = [(29, 66, 138), (253, 192, 45), (20, 20, 20), (240, 240, 240)][rng.integers(4)]
                g.chord([cx - hw * 1.06, hy - hh * 1.1, cx + hw * 1.06, hy + hh * 0.5], 180, 360, fill=cap)
                g.rectangle([cx - hw * 1.1, hy - hh * 0.32, cx + hw * 1.25, hy - hh * 0.2], fill=shade(cap, 0.8))
            elif st < 0.85:                                                       # hair
                hc = hairs[rng.integers(len(hairs))]
                g.chord([cx - hw * 1.05, hy - hh * 1.07, cx + hw * 1.05, hy + hh * 0.75], 180, 360, fill=hc)
                if rng.random() < 0.2:                                            # longer hair to the shoulders
                    g.rectangle([cx - hw * 1.05, hy - hh * 0.2, cx - hw * 0.72, hy + hh * 1.2], fill=hc)
                    g.rectangle([cx + hw * 0.72, hy - hh * 0.2, cx + hw * 1.05, hy + hh * 1.2], fill=hc)
            if rng.random() < 0.03:                                               # phone screen
                g.rectangle([cx + ww * 0.05, hy - hh * 0.1, cx + ww * 0.18, hy + hh * 0.55], fill=(190, 225, 255))
            x += ww
        # seat backs of the row in front hide the laps and legs
        g.rectangle([0, y0 + rh * 0.80, w, y0 + rh * 0.98], fill=seat_c)
        g.rectangle([0, y0 + rh * 0.80, w, y0 + rh * 0.82], fill=shade(seat_c, 1.6))
        # the row in front casts a little shadow on the bottom of this one
        sh = Image.new('L', (w, int(rh * 0.25)), 0)
        grad = np.linspace(0, 90, sh.height, dtype=np.float32)[:, None].repeat(w, 1)
        dark = Image.fromarray(grad.astype(np.uint8))
        band = im.crop((0, int(y0 + rh * 0.75), w, int(y0 + rh * 0.75) + sh.height))
        band = Image.composite(Image.new('RGB', band.size, (8, 8, 12)), band, dark)
        im.paste(band, (0, int(y0 + rh * 0.75)))
    im = im.resize((W, Hh), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.4))
    # light from the court and the catwalks: each row brighter at the top (faces, shoulders) and
    # darker down the torsos, plus a fine noise so flat colours read as cloth
    a = np.asarray(im, np.float32)
    t = (np.arange(Hh) % (Hh / rows)) / (Hh / rows)
    a *= (1.08 - 0.32 * t ** 1.3)[:, None, None]
    a *= 1 + rng.normal(0, 0.035, a.shape[:2])[..., None]
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(out, quality=82)


def net(out, S=512):
    """Net texture with alpha: diamond mesh of white cord. u wraps around, v runs top to bottom."""
    im = Image.new('RGBA', (S, S), (255, 255, 255, 0))
    g = ImageDraw.Draw(im)
    n = 12
    for k in range(-n, 2 * n):
        x0 = k * S / n
        g.line([(x0, 0), (x0 + S, S)], fill=(250, 250, 250, 255), width=7)
        g.line([(x0, 0), (x0 - S, S)], fill=(250, 250, 250, 255), width=7)
    g.rectangle([0, 0, S, 14], fill=(250, 250, 250, 255))
    im.save(out)


def basketball(out, W=1024, Hh=512):
    """Equirectangular basketball: pebbled orange with 8-panel black channels."""
    lon = (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(Hh) + 0.5) / Hh * np.pi
    LO, LA = np.meshgrid(lon, lat)
    x = np.cos(LA) * np.cos(LO); y = np.cos(LA) * np.sin(LO); z = np.sin(LA)
    w = 0.022
    seam = (np.abs(x) < w) | (np.abs(y) < w)
    # two curved seams: circles around the +/- x axis
    ang = np.arccos(np.clip(np.abs(x), -1, 1))
    seam |= np.abs(ang - np.radians(52)) < w * 1.1
    base = np.array([0.80, 0.33, 0.10])
    pebble = 1 + 0.10 * (rng.random((Hh, W)) - 0.5)
    img = base[None, None] * pebble[..., None]
    img[seam] = [0.06, 0.04, 0.03]
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8)).save(out, quality=90)


def ads(out, W=2048, Hh=128):
    """LED ribbon / scorer's table panel: the home team's words and generic arena graphics, no
    real brands."""
    im = Image.new('RGB', (W, Hh), (8, 12, 30))
    g = ImageDraw.Draw(im)
    blocks = [(2, ROYAL, 'GOLDEN STATE WARRIORS', GOLD), (1, (140, 0, 40), 'DEFENSE', (255, 255, 255)),
              (1, GOLD, "LET'S GO", ROYAL), (2, (12, 22, 60), 'GOLDEN STATE WARRIORS', (255, 255, 255)),
              (1, (20, 70, 160), 'TIP-OFF', (255, 255, 255)), (1, (30, 30, 30), 'REPLAY', (120, 220, 255))]
    unit = W / sum(b[0] for b in blocks)
    x = 0
    for span, bg, txt, fg in blocks:
        bw = span * unit
        g.rectangle([x, 0, x + bw, Hh], fill=bg)
        g.rectangle([x, 0, x + bw, Hh * 0.06], fill=tuple(min(255, int(v * 1.3) + 20) for v in bg))
        px = int(Hh * 0.56)
        while px > 10 and g.textlength(txt, font=font_x(px)) > bw * 0.86:   # fit text inside its panel
            px -= 2
        g.text((x + bw / 2, Hh / 2), txt, font=font_x(px), fill=fg, anchor='mm')
        x += bw
    im.save(out, quality=90)


def arc_text(im, text, cx, cy, r, fnt, fill, top=True, spread=150):
    """Letters set along a circle of radius r around (cx, cy), reading left to right, on the top
    arc (upright) or the bottom arc (also upright, read from below)."""
    g = ImageDraw.Draw(im)
    widths = [g.textlength(ch, font=fnt) for ch in text]
    total = sum(widths)
    ang = min(spread, math.degrees(total / r) * 1.15)
    a = -ang / 2
    for ch, w in zip(text, widths):
        da = math.degrees(w / r) * ang / max(1e-6, math.degrees(total / r))
        mid = a + da / 2
        a += da
        t = math.radians(mid)
        x = cx + r * math.sin(t)
        y = cy - r * math.cos(t) if top else cy + r * math.cos(t)
        S = int(fnt.size * 1.6)
        tile = Image.new('RGBA', (S, S), (0, 0, 0, 0))
        ImageDraw.Draw(tile).text((S / 2, S / 2), ch, font=fnt, fill=fill, anchor='mm')
        tile = tile.rotate(-mid if top else mid, resample=Image.BICUBIC)
        im.alpha_composite(tile, (int(x - S / 2), int(y - S / 2)))


def board_logo(out, S=1024):
    """Center-court emblem: a gold ball in a ring with the home team's words around it. A generic
    mark in the team colours, not any team's or league's logo."""
    im = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    g = ImageDraw.Draw(im)
    c = S / 2
    g.ellipse([0, 0, S - 1, S - 1], fill=ROYAL + (255,))
    for rr, w in ((0.47, 10), (0.33, 8)):
        R = S * rr
        g.ellipse([c - R, c - R, c + R, c + R], outline=GOLD + (255,), width=w)
    arc_text(im, 'GOLDEN STATE', c, c, S * 0.40, font_x(int(S * 0.085)), GOLD + (255,), top=True)
    arc_text(im, 'WARRIORS', c, c, S * 0.40, font_x(int(S * 0.085)), GOLD + (255,), top=False)
    for side in (-1, 1):                         # small stars between the words
        x, y = c + side * S * 0.40, c
        pts = [(x + S * 0.03 * math.cos(math.radians(90 + k * 36)) * (1 if k % 2 == 0 else 0.45),
                y - S * 0.03 * math.sin(math.radians(90 + k * 36)) * (1 if k % 2 == 0 else 0.45)) for k in range(10)]
        g.polygon(pts, fill=GOLD + (255,))
    r = S * 0.24                                 # the ball: gold, with royal seams
    g.ellipse([c - r, c - r, c + r, c + r], fill=GOLD + (255,))
    sw = int(S * 0.016)
    g.line([c - r, c, c + r, c], fill=ROYAL + (255,), width=sw)
    g.line([c, c - r, c, c + r], fill=ROYAL + (255,), width=sw)
    g.arc([c - r * 1.75, c - r * 1.02, c - r * 0.32, c + r * 1.02], -58, 58, fill=ROYAL + (255,), width=sw)
    g.arc([c + r * 0.32, c - r * 1.02, c + r * 1.75, c + r * 1.02], 122, 238, fill=ROYAL + (255,), width=sw)
    im.save(out)


def apron(out, W=2048, Hh=1304, xo=66, yo=42):
    """Out-of-bounds apron from the court edge (94 x 50) to the stands (2*xo x 2*yo ft):
    royal blue, a gold pinstripe 2 ft outside the boundary and the home team's words along both
    baselines, reading from the court. u = (x + xo) / (2 xo), v = (y + yo) / (2 yo)."""
    SS = 2
    w, h = W * SS, Hh * SS
    sx, sy = w / (2 * xo), h / (2 * yo)
    P = lambda x, y: ((x + xo) * sx, (yo - y) * sy)
    im = Image.new('RGB', (w, h), ROYAL)
    g = ImageDraw.Draw(im)
    lw = 2 / 12
    for d in (2.0, 2.0 + lw * 1.8):              # double pinstripe
        a, b = P(-47 - d, 25 + d), P(47 + d, -25 - d)
        g.rectangle([a[0], a[1], b[0], b[1]], outline=GOLD, width=max(2, int(lw * 0.6 * sx)))
    # baseline words, each side of the stanchion: letters 2.4 ft tall, just beyond the pinstripe,
    # rotated to read from the court
    for s in (-1, 1):
        for word, y0, y1 in (('GOLDEN STATE', -22.5, -4.2), ('WARRIORS', 4.2, 22.5)):
            Lft, Hft = y1 - y0, 2.4
            tw, th = int(Lft * sy), int(Hft * sx * 1.25)
            tile = Image.new('RGBA', (tw, th), (0, 0, 0, 0))
            f = font_x(int(Hft * sx))
            tg = ImageDraw.Draw(tile)
            sc = min(1.0, tw * 0.96 / tg.textlength(word, font=f))
            f = font_x(int(Hft * sx * sc))
            tg.text((tw / 2, th / 2), word, font=f, fill=GOLD + (255,), anchor='mm')
            # read from the court: the bottom of the letters faces the baseline
            tile = tile.rotate(-90 if s > 0 else 90, expand=True)
            if s > 0:
                cx, cy = P(50.9, (y0 + y1) / 2 * -1)
            else:
                cx, cy = P(-50.9, (y0 + y1) / 2)
            im.paste(tile, (int(cx - tile.width / 2), int(cy - tile.height / 2)), tile)
    im = im.resize((W, Hh), Image.LANCZOS)
    arr = np.asarray(im, np.float32) / 255
    arr *= (1 + rng.normal(0, 0.01, arr.shape[:2]))[..., None]       # a little paint texture
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(out, quality=90)


def screen(out, W=1024, Hh=576):
    """Jumbotron screen: score bug style graphic."""
    im = Image.new('RGB', (W, Hh), (5, 10, 25))
    g = ImageDraw.Draw(im)
    for i in range(0, Hh, 4):
        g.line([0, i, W, i], fill=(10, 18, 40))
    g.rectangle([0, Hh * 0.72, W, Hh], fill=(20, 40, 100))
    g.text((W / 2, Hh * 0.36), 'GAME NIGHT', font=font(int(Hh * 0.2)), fill=(255, 199, 44), anchor='mm')
    g.text((W / 2, Hh * 0.86), 'HOME  vs  AWAY', font=font(int(Hh * 0.12)), fill=(255, 255, 255), anchor='mm')
    im.save(out, quality=88)


def court_floor(out, W=4096, Hh=2048, key=ROYAL, logo_path=None, wood_path=None):
    """Playing surface 94 x 50 ft: maple boards + regulation NBA markings, baked into one map.
    u = (x + 47) / 94, v = (y + 25) / 50 (Blender court coordinates, image top = +y)."""
    SS = 2
    w, h = W * SS, Hh * SS
    sx, sy = w / 94.0, h / 50.0
    def P(x, y):           # court feet -> supersampled px
        return ((x + 47) * sx, (25 - y) * sy)
    lw = 2.0 / 12.0        # line width ft
    paint = Image.new('L', (w, h), 0); gp = ImageDraw.Draw(paint)
    lines = Image.new('L', (w, h), 0); gl = ImageDraw.Draw(lines)

    def rect(g, x0, y0, x1, y1, fill=255):
        a, b = P(x0, y1), P(x1, y0)
        g.rectangle([a[0], a[1], b[0], b[1]], fill=fill)

    def ring(g, cx, cy, r_out, width, a0=0, a1=360, fill=255):
        # annulus segment, angles in degrees (0 = +x, counter-clockwise in court space)
        n = max(16, int(abs(a1 - a0) * r_out * 0.8))
        pts_o, pts_i = [], []
        for i in range(n + 1):
            a = math.radians(a0 + (a1 - a0) * i / n)
            pts_o.append(P(cx + r_out * math.cos(a), cy + r_out * math.sin(a)))
            pts_i.append(P(cx + (r_out - width) * math.cos(a), cy + (r_out - width) * math.sin(a)))
        g.polygon(pts_o + pts_i[::-1], fill=fill)

    def disc(g, cx, cy, r, fill=255):
        a, b = P(cx - r, cy + r), P(cx + r, cy - r)
        g.ellipse([a[0], a[1], b[0], b[1]], fill=fill)

    # paint: keys and center circle
    for s in (-1, 1):
        rect(gp, min(s * 47, s * 28), -8, max(s * 47, s * 28), 8)
    disc(gp, 0, 0, 6)

    # boundary and midcourt
    rect(gl, -47, 25 - lw, 47, 25); rect(gl, -47, -25, 47, -25 + lw)
    rect(gl, -47, -25, -47 + lw, 25); rect(gl, 47 - lw, -25, 47, 25)
    rect(gl, -lw / 2, -25, lw / 2, 25)
    ring(gl, 0, 0, 6, lw); ring(gl, 0, 0, 2, lw)
    for s in (-1, 1):
        bx = s * 47; hx = s * 41.75; fx = s * 28
        x0, x1 = min(bx, fx), max(bx, fx)
        # lane lines and free-throw line
        rect(gl, x0, 8 - lw, x1, 8); rect(gl, x0, -8, x1, -8 + lw)
        rect(gl, fx - lw / 2, -8, fx + lw / 2, 8)
        # free-throw circle: solid half toward midcourt, dashed half inside the lane
        a_out = (90, 270) if s > 0 else (-90, 90)
        ring(gl, fx, 0, 6, lw, *a_out)
        a_in = (-90, 90) if s > 0 else (90, 270)
        for k in range(8):
            if k % 2 == 0:
                aa = a_in[0] + (a_in[1] - a_in[0]) * k / 8
                ring(gl, fx, 0, 6, lw, aa, aa + (a_in[1] - a_in[0]) / 8 * 0.9)
        # lane hash marks (7, 8, 11, 14 ft from the baseline), outside both lane lines
        for d in (7, 8, 11, 14):
            xx = bx - s * d
            for yy in (8, -8):
                ys = 1 if yy > 0 else -1
                rect(gl, xx - lw / 2 if d != 8 else xx - lw * 3, min(yy, yy + ys * 0.5),
                     xx + lw / 2 if d != 8 else xx + lw * 3, max(yy, yy + ys * 0.5))
        # restricted area: 4 ft arc around the basket
        a_ra = (90, 270) if s > 0 else (-90, 90)
        ring(gl, hx, 0, 4 + lw, lw, *a_ra)
        for yy in (4, -4 - lw):
            rect(gl, min(hx, hx + s * 1.0), yy, max(hx, hx + s * 1.0), yy + lw)
        # three-point line
        dx = math.sqrt(23.75 ** 2 - 22 ** 2)
        cx3 = hx - s * dx
        for yy in (22 - lw / 2, -22 - lw / 2):
            rect(gl, min(bx, cx3), yy, max(bx, cx3), yy + lw)
        th = math.degrees(math.asin(22 / 23.75))
        a3 = (180 - th, 180 + th) if s > 0 else (-th, th)
        ring(gl, hx, 0, 23.75 + lw / 2, lw, *a3)
        # sideline hash marks 28 ft from the baseline
        for yy, ys in ((25, -1), (-25, 1)):
            xx = bx - s * 28
            rect(gl, xx - lw / 2, min(yy, yy + ys * 3), xx + lw / 2, max(yy, yy + ys * 3))

    paint = np.asarray(paint.resize((W, Hh), Image.LANCZOS), np.float32)[..., None] / 255
    lines = np.asarray(lines.resize((W, Hh), Image.LANCZOS), np.float32)[..., None] / 255
    woodimg = np.asarray(Image.open(wood_path).convert('RGB').resize((W, Hh)), np.float32) / 255
    lum = woodimg.mean(2, keepdims=True) / 0.60
    kc = np.array(key, np.float32) / 255
    img = woodimg * (1 - paint) + np.clip(kc * (0.85 + 0.15 * lum), 0, 1) * paint
    if logo_path:
        lg = Image.open(logo_path).convert('RGBA')
        size = int(11.4 * sy / SS)              # inside the 12 ft centre circle
        lg = np.asarray(lg.resize((size, size), Image.LANCZOS), np.float32) / 255
        cx, cy = W // 2 - size // 2, Hh // 2 - size // 2
        a = lg[..., 3:4]
        lines[cy:cy + size, cx:cx + size] *= (1 - a)
    img = img * (1 - lines) + np.array(GOLD, np.float32) / 255 * lines
    if logo_path:
        img[cy:cy + size, cx:cx + size] = img[cy:cy + size, cx:cx + size] * (1 - a) + lg[..., :3] * a
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(out, quality=90)


def shotclock(out, W=256, Hh=128):
    im = Image.new('RGB', (W, Hh), (10, 10, 10))
    g = ImageDraw.Draw(im)
    g.text((W / 2, Hh / 2), '24', font=font(int(Hh * 0.85)), fill=(255, 40, 30), anchor='mm')
    im.save(out)


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'jersey':
        jersey(sys.argv[2])
    elif what == 'skin':
        skin(sys.argv[2])
    elif what == 'court':
        d = sys.argv[2]; os.makedirs(d, exist_ok=True)
        wood(os.path.join(d, 'wood.jpg'))
        crowd(os.path.join(d, 'crowd.jpg'))
        net(os.path.join(d, 'net.png'))
        basketball(os.path.join(d, 'basketball.jpg'))
        ads(os.path.join(d, 'ads.jpg'))
        board_logo(os.path.join(d, 'logo.png'))
        apron(os.path.join(d, 'apron.jpg'))
        screen(os.path.join(d, 'screen.jpg'))
        shotclock(os.path.join(d, 'shotclock.png'))
        court_floor(os.path.join(d, 'floor.jpg'), logo_path=os.path.join(d, 'logo.png'),
                    wood_path=os.path.join(d, 'wood.jpg'))
