"""Signed-distance description of the stylized player (units: feet).

Style: tall rounded head with a flat-top hair cap, big wedge nose, closed-eye lines,
slim limbs, a boxy tank top and shorts with contrast piping, chunky sneakers.
Each garment is its own closed surface (meshed separately), like a toy figure.

Blender convention: Z up, the character faces -Y, its left side is +X.
Shared by make_body_mesh.py (marching cubes) and build_player.py (skeleton).
"""
import numpy as np

H = 6.6
C45 = np.sqrt(0.5)
FWD = np.array([0.0, -1.0, 0.0])

# ---- skeleton joints ------------------------------------------------------
J = {}
J['hips'] = np.array([0.0, 0.02, 2.55])
J['spine'] = np.array([0.0, 0.02, 2.85])
J['spine1'] = np.array([0.0, 0.02, 3.30])
J['spine2'] = np.array([0.0, 0.02, 3.75])
J['chest_top'] = np.array([0.0, 0.02, 4.15])
J['neck'] = np.array([0.0, 0.02, 4.20])
J['head'] = np.array([0.0, 0.02, 4.50])
J['head_top'] = np.array([0.0, 0.02, 6.60])
L_UA, L_FA, L_PALM, L_FING = 0.95, 0.85, 0.22, 0.20
for s, side in ((1, 'L'), (-1, 'R')):
    d = np.array([s * C45, 0.0, -C45])          # A-pose, 45 degrees down
    n = np.array([-s * C45, 0.0, -C45])         # palm normal: down and in
    S = np.array([s * 0.60, 0.02, 4.10])
    E = S + L_UA * d
    W = E + L_FA * d
    J['clav_' + side] = np.array([s * 0.10, 0.02, 4.05])
    J['shoulder_' + side] = S
    J['elbow_' + side] = E
    J['fmid_' + side] = (E + W) / 2
    J['wrist_' + side] = W
    J['knuckle_' + side] = W + L_PALM * d
    J['fingertip_' + side] = W + (L_PALM + L_FING) * d
    J['armdir_' + side] = d
    J['palm_n_' + side] = n
    J['thumb0_' + side] = W + 0.04 * d + 0.09 * FWD + 0.02 * n
    J['thumb1_' + side] = W + 0.19 * d + 0.19 * FWD + 0.05 * n
    J['hip_' + side] = np.array([s * 0.27, 0.02, 2.45])
    J['knee_' + side] = np.array([s * 0.27, -0.01, 1.45])
    J['ankle_' + side] = np.array([s * 0.27, 0.05, 0.42])
    J['ball_' + side] = np.array([s * 0.27, -0.45, 0.10])
    J['toe_' + side] = np.array([s * 0.27, -0.75, 0.10])


# ---- SDF primitives (numpy, p is (N,3)) -----------------------------------
def sd_round_cone(p, a, b, ra, rb):
    """Tapered capsule from a (radius ra) to b (radius rb). iq's formula."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    ba = b - a
    l2 = ba @ ba
    rr = ra - rb
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pa = p - a
    y = pa @ ba
    z = y - l2
    xv = pa * l2 - np.outer(y, ba)
    x2 = np.einsum('ij,ij->i', xv, xv)
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2
    out = np.empty(len(p))
    m1 = np.sign(z) * a2 * z2 > k
    m2 = (~m1) & (np.sign(y) * a2 * y2 < k)
    m3 = ~(m1 | m2)
    out[m1] = np.sqrt(x2[m1] + z2[m1]) * il2 - rb
    out[m2] = np.sqrt(x2[m2] + y2[m2]) * il2 - ra
    out[m3] = (np.sqrt(x2[m3] * a2 * il2) + y[m3] * rr) * il2 - ra
    return out


def sd_ellipsoid(p, c, r, basis=None):
    q = p - np.asarray(c, float)
    if basis is not None:
        q = q @ np.asarray(basis, float).T
    r = np.asarray(r, float)
    k0 = np.linalg.norm(q / r, axis=1)
    k1 = np.linalg.norm(q / (r * r), axis=1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def sd_round_box(p, c, half, rad, basis=None):
    q = p - np.asarray(c, float)
    if basis is not None:
        q = q @ np.asarray(basis, float).T
    q = np.abs(q) - (np.asarray(half, float) - rad)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0) - rad


def sd_sphere(p, c, r):
    return np.linalg.norm(p - np.asarray(c, float), axis=1) - r


def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smin_all(ds, k):
    out = ds[0]
    for d in ds[1:]:
        out = smin(out, d, k)
    return out


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def shell(sd, out=0.018, inner=0.05):
    """A layer that sits on top of surface sd: from `inner` below it to `out` above."""
    return np.maximum(sd - out, -(sd + inner))


# ---- head -----------------------------------------------------------------
HEAD_C = np.array([0.0, 0.0, 5.55])


def sd_head_shape(p, grow=0.0):
    q = p.copy()
    # narrower toward the chin
    q[:, 0] = q[:, 0] * (1 + 0.07 * np.clip(5.6 - p[:, 2], 0, 2))
    return sd_round_box(q, HEAD_C, (0.60 + grow, 0.52 + grow, 1.02 + grow), 0.48 + grow)


def sd_head(p):
    head = sd_head_shape(p)
    nose = sd_round_cone(p, (0, -0.47, 5.74), (0, -0.69, 5.08), 0.045, 0.125)
    nose = np.maximum(nose, 5.00 - p[:, 2])
    return smin(head, nose, 0.05)


def hairline(p):
    x, y = p[:, 0], p[:, 1]
    hl = 6.02 - 0.40 * smoothstep(-0.46, -0.30, y) - 0.30 * smoothstep(0.0, 0.45, y)
    return hl


def sd_hair(p):
    q = p.copy()
    q[:, 0] = q[:, 0] * (1 + 0.07 * np.clip(5.6 - p[:, 2], 0, 2))
    cap = sd_round_box(q, (0, 0.02, 5.93), (0.655, 0.575, 0.68), 0.46)
    return np.maximum(cap, hairline(p) - p[:, 2])


# ---- torso and garments -----------------------------------------------------
ARMHOLE_R = 0.30


def _armhole_c(s):
    return (s * 0.63, 0.02, 4.06)


def sd_jersey_raw(p):
    j = smin(sd_round_box(p, (0, 0.02, 3.30), (0.57, 0.37, 0.80), 0.24),
             sd_ellipsoid(p, (0, 0.02, 4.04), (0.56, 0.35, 0.31)), 0.15)
    return np.maximum(j, 2.50 - p[:, 2])


def sd_neck_cut(p):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    v = np.maximum.reduce([4.02 + 0.95 * np.abs(x) - z, y + 0.02, np.abs(x) - 0.30])
    back = sd_sphere(p, (0, 0.06, 4.42), 0.26)
    return np.minimum(v, back)


def sd_cuts(p):
    return np.minimum.reduce([sd_neck_cut(p), sd_sphere(p, _armhole_c(1), ARMHOLE_R),
                              sd_sphere(p, _armhole_c(-1), ARMHOLE_R)])


def sd_jersey(p):
    return np.maximum(sd_jersey_raw(p), -sd_cuts(p))


def sd_jersey_trim(p):
    j = sd_jersey_raw(p)
    sh = shell(j, 0.02, 0.05)
    hem = np.abs(p[:, 2] - 2.535) - 0.045
    edge = np.abs(sd_cuts(p)) - 0.038
    return np.maximum(sh, np.minimum(hem, edge))


def sd_shorts_legs(p):
    out = []
    for s in (1, -1):
        leg = sd_round_cone(p, (s * 0.29, 0.02, 2.35), (s * 0.31, 0.02, 1.62), 0.245, 0.245)
        out.append(np.maximum(leg, 1.68 - p[:, 2]))
    return np.minimum(out[0], out[1])


def sd_shorts(p):
    pel = sd_round_box(p, (0, 0.02, 2.32), (0.54, 0.33, 0.30), 0.24)
    return smin(pel, sd_shorts_legs(p), 0.10)


def sd_shorts_trim(p):
    sh_leg = shell(sd_shorts_legs(p), 0.02, 0.05)
    hem = np.maximum(sh_leg, np.abs(p[:, 2] - 1.715) - 0.04)
    sh = shell(sd_shorts(p), 0.02, 0.05)
    side = np.maximum.reduce([sh, np.abs(p[:, 1] - 0.02) - 0.045, 0.30 - np.abs(p[:, 0]),
                              p[:, 2] - 2.55])
    return np.minimum(hem, side)


# ---- body core (skin) -------------------------------------------------------
def _hand_basis(side):
    return np.array([J['armdir_' + side], FWD, J['palm_n_' + side]])


def sd_arms(p):
    parts = []
    for side in 'LR':
        S, E, W, d = (J[k + side] for k in ('shoulder_', 'elbow_', 'wrist_', 'armdir_'))
        parts.append(smin(sd_round_cone(p, S, E, 0.105, 0.088),
                          sd_round_cone(p, E, W + 0.04 * d, 0.088, 0.068), 0.03))
    return np.minimum(parts[0], parts[1])


def sd_hands(p):
    parts = []
    for side in 'LR':
        W, d, n = (J[k + side] for k in ('wrist_', 'armdir_', 'palm_n_'))
        Bm = _hand_basis(side)
        wrist = sd_round_cone(p, W - 0.10 * d, W + 0.05 * d, 0.068, 0.07)
        palm = sd_round_box(p, W + 0.115 * d, (0.125, 0.112, 0.046), 0.044, Bm)
        fingers = []
        for off, ln in ((0.083, 0.165), (0.027, 0.185), (-0.029, 0.172), (-0.083, 0.135)):
            a = W + 0.20 * d + off * FWD
            fingers.append(sd_round_cone(p, a, a + ln * d + 0.02 * n, 0.029, 0.026))
        thumb = sd_round_cone(p, J['thumb0_' + side], J['thumb1_' + side], 0.04, 0.032)
        hand = smin(palm, np.minimum.reduce(fingers), 0.02)
        hand = smin(hand, thumb, 0.03)
        parts.append(smin(hand, wrist, 0.04))
    return np.minimum(parts[0], parts[1])


def sd_legs(p, extra=0.0):
    out = []
    for side in 'LR':
        Hp, K, A, Bf = J['hip_' + side], J['knee_' + side], J['ankle_' + side], J['ball_' + side]
        leg = smin_all([
            sd_round_cone(p, Hp, K, 0.13 + extra, 0.10 + extra),
            sd_round_cone(p, K, A, 0.10 + extra, 0.08 + extra),
        ], 0.03)
        if extra == 0.0:
            leg = smin(leg, sd_round_cone(p, A, Bf + np.array([0, 0, 0.04]), 0.09, 0.07), 0.04)
        out.append(leg)
    return np.minimum(out[0], out[1])


def sd_body(p):
    torso = smin(sd_round_box(p, (0, 0.02, 3.40), (0.49, 0.30, 0.85), 0.22),
                 sd_round_cone(p, (-0.50, 0.02, 4.06), (0.50, 0.02, 4.06), 0.15, 0.15), 0.1)
    neck = sd_round_cone(p, (0, 0.02, 4.10), (0, 0.02, 4.75), 0.17, 0.17)
    core = smin_all([torso, neck, sd_arms(p), sd_legs(p)], 0.06)
    return smin(core, sd_head(p), 0.06)


# ---- socks and shoes --------------------------------------------------------
def sd_socks(p):
    s = sd_legs(p, extra=0.025)
    return np.maximum.reduce([s, p[:, 2] - 0.80, 0.35 - p[:, 2]])


def sd_shoe(p):
    p = p - np.array([0.0, 0.0, 0.034])    # sole bottom sits on z = 0
    out = []
    for side in 'LR':
        x = J['ankle_' + side][0]
        A = J['ankle_' + side]
        shoe = smin_all([
            sd_round_box(p, (x, -0.17, 0.24), (0.215, 0.55, 0.21), 0.16),
            sd_ellipsoid(p, (x, -0.50, 0.17), (0.215, 0.28, 0.16)),
            sd_round_cone(p, A + np.array([0, 0.03, 0.0]), A + np.array([0, 0.05, 0.20]), 0.17, 0.155),
        ], 0.10)
        out.append(shoe)
    return np.minimum(out[0], out[1])


def sd_soles(p):
    sh = sd_shoe(p)
    sole = np.maximum(sh - 0.028, p[:, 2] - 0.12)
    cap = np.maximum.reduce([sh - 0.022, p[:, 1] + 0.58, p[:, 2] - 0.26])
    return np.minimum(sole, cap)


def lace_points():
    """Crossing laces on top of each shoe, sitting on the shoe surface."""
    segs = []
    for side in 'LR':
        x = J['ankle_' + side][0]
        for i, y in enumerate(np.linspace(-0.46, -0.08, 4)):
            for a, b in (((x - 0.085, y + 0.04), (x + 0.085, y - 0.05)), ((x + 0.085, y + 0.04), (x - 0.085, y - 0.05))):
                pts = []
                for (px, py) in (a, b):
                    zs = np.linspace(0.75, 0.05, 400)
                    q = np.stack([np.full_like(zs, px), np.full_like(zs, py), zs], 1)
                    dd = sd_shoe(q)
                    zsurf = zs[np.argmax(dd < 0)]
                    pts.append(np.array([px, py, zsurf + 0.008]))
                segs.append(pts)
    return segs


_LACES = None


def sd_laces(p):
    global _LACES
    if _LACES is None:
        _LACES = lace_points()
    return np.minimum.reduce([sd_round_cone(p, a, b, 0.022, 0.022) for a, b in _LACES])


# ---- pieces: name -> (sdf, material, bounds lo, bounds hi, grid step) ------
PIECES = {
    'Body': (sd_body, 'Skin', (-2.05, -0.95, 0.05), (2.05, 0.62, 6.62), 0.0105),
    'Hands': (sd_hands, 'Skin', (-2.32, -0.32, 2.50), (2.32, 0.25, 3.62), 0.004),
    'Hair': (sd_hair, 'Hair', (-0.80, -0.70, 5.10), (0.80, 0.72, 6.68), 0.010),
    'Jersey': (sd_jersey, 'Jersey', (-0.75, -0.50, 2.40), (0.75, 0.52, 4.45), 0.010),
    'JerseyTrim': (sd_jersey_trim, 'Trim', (-0.78, -0.52, 2.42), (0.78, 0.54, 4.45), 0.006),
    'Shorts': (sd_shorts, 'Shorts', (-0.68, -0.40, 1.55), (0.68, 0.42, 2.72), 0.010),
    'ShortsTrim': (sd_shorts_trim, 'Trim', (-0.70, -0.42, 1.58), (0.70, 0.44, 2.60), 0.006),
    'Socks': (sd_socks, 'Socks', (-0.45, -0.20, 0.30), (0.45, 0.25, 0.86), 0.006),
    'Shoes': (sd_shoe, 'Shoes', (-0.55, -0.85, -0.01), (0.55, 0.50, 0.75), 0.008),
    'Soles': (sd_soles, 'Sole', (-0.55, -0.87, -0.02), (0.55, 0.52, 0.34), 0.006),
    'Laces': (sd_laces, 'Laces', (-0.45, -0.60, 0.20), (0.45, 0.10, 0.70), 0.005),
}
