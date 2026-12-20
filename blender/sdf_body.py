"""Signed-distance description of the player (units: feet), TV-broadcast style.

An athlete with real proportions (6.6 ft, head about 1/7.5 of the height, legs about half),
built from smooth-blended anatomical volumes: skull, jaw, brow, nose, lips, ears; neck and
trapezius; rib cage, pecs, lats, abdomen, pelvis, glutes; deltoids, biceps, triceps, forearms;
quads, hamstrings, knees, calves. Clothing is separate thin shells over the body: an NBA tank
jersey with piping, long baggy shorts with a side stripe, crew socks, high-top shoes.
Hair comes in three swappable pieces (short cut, high top, beard) plus brows; the eyes are
separate small pieces.

Blender convention: Z up, the character faces -Y, its left side is +X.
Shared by make_body_mesh.py (marching cubes), build_player.py (skeleton, weights, UVs)
and anim_clips.py (pose targets).
"""
import numpy as np

H = 6.6
C45 = np.sqrt(0.5)
FWD = np.array([0.0, -1.0, 0.0])

# ---- landmarks (heights in ft) ------------------------------------------------
Z_ANKLE, Z_KNEE, Z_HIPJ = 0.36, 1.92, 3.40
Z_CROTCH = 3.02
Z_WAIST = 4.02           # shorts waistband
Z_HEM = 2.16             # shorts hem, just above the knee
Z_JERSEY_HEM = 3.62      # tucked in under the waistband
Z_CHEST_TOP = 5.30
Z_SHOULDER = 5.22
Z_NECK, Z_HEADJ, Z_CHIN, Z_TOP = 5.36, 5.80, 5.71, 6.60
HIP_X, SHOULDER_X = 0.30, 0.70

# ---- skeleton joints ------------------------------------------------------
J = {}
J['hips'] = np.array([0.0, 0.02, 3.52])
J['spine'] = np.array([0.0, 0.02, 3.82])
J['spine1'] = np.array([0.0, 0.02, 4.30])
J['spine2'] = np.array([0.0, 0.02, 4.80])
J['chest_top'] = np.array([0.0, 0.02, Z_CHEST_TOP])
J['neck'] = np.array([0.0, 0.04, Z_NECK])
J['head'] = np.array([0.0, 0.03, Z_HEADJ])
J['head_top'] = np.array([0.0, 0.03, Z_TOP])
L_UA, L_FA, L_PALM, L_FING = 1.12, 0.95, 0.34, 0.30
PALM_OFF, PALM_HALF = 0.17, 0.055        # wrist -> palm centre, palm half thickness
for s, side in ((1, 'L'), (-1, 'R')):
    d = np.array([s * C45, 0.0, -C45])          # A-pose, 45 degrees down
    n = np.array([-s * C45, 0.0, -C45])         # palm normal: down and in
    S = np.array([s * SHOULDER_X, 0.02, Z_SHOULDER])
    E = S + L_UA * d
    W = E + L_FA * d
    J['clav_' + side] = np.array([s * 0.12, 0.03, 5.20])
    J['shoulder_' + side] = S
    J['elbow_' + side] = E
    J['fmid_' + side] = (E + W) / 2
    J['wrist_' + side] = W
    J['knuckle_' + side] = W + L_PALM * d
    J['fingertip_' + side] = W + (L_PALM + L_FING) * d
    J['armdir_' + side] = d
    J['palm_n_' + side] = n
    J['thumb0_' + side] = W + 0.06 * d + 0.12 * FWD + 0.03 * n
    J['thumb1_' + side] = W + 0.27 * d + 0.25 * FWD + 0.07 * n
    J['hip_' + side] = np.array([s * HIP_X, 0.02, Z_HIPJ])
    J['knee_' + side] = np.array([s * HIP_X, -0.02, Z_KNEE])
    J['ankle_' + side] = np.array([s * HIP_X, 0.06, Z_ANKLE])
    J['ball_' + side] = np.array([s * HIP_X, -0.52, 0.09])
    J['toe_' + side] = np.array([s * HIP_X, -0.88, 0.09])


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


def smax(a, b, k):
    return -smin(-a, -b, k)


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


def basis_along(d, up=(0, -1, 0)):
    """Rows: x', y', z' with z' along d (for ellipsoids aligned with a limb)."""
    d = np.asarray(d, float); d = d / np.linalg.norm(d)
    u = np.asarray(up, float); u = u - d * (u @ d); u /= np.linalg.norm(u)
    x = np.cross(u, d)
    return np.array([x, u, d])


def sd_limb_ellipsoid(p, a, b, t, r_side, r_front, shift=(0, 0, 0)):
    """Muscle belly along the limb a->b at fraction t; radii across (side, front), half length along."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = b - a; L = np.linalg.norm(d)
    c = a + d * t + np.asarray(shift, float)
    return sd_ellipsoid(p, c, (r_side, r_front, L * 0.33), basis_along(d))


# ---- head ---------------------------------------------------------------------
HEAD_C = np.array([0.0, 0.03, 6.18])
EYE_Z, EYE_X, EYE_Y = 6.125, 0.088, -0.186


def sd_skull(p, grow=0.0):
    cran = sd_ellipsoid(p, (0, 0.05, 6.23), (0.255 + grow, 0.315 + grow, 0.37 + grow))
    jaw = sd_ellipsoid(p, (0, -0.05, 5.94), (0.205 + grow, 0.245 + grow, 0.225 + grow))
    return smin(cran, jaw, 0.09)


def sd_head(p):
    h = sd_skull(p)
    chin = sd_ellipsoid(p, (0, -0.215, 5.77), (0.085, 0.06, 0.07))
    h = smin(h, chin, 0.05)
    brow = sd_ellipsoid(p, (0, -0.225, 6.205), (0.205, 0.07, 0.055))
    h = smin(h, brow, 0.05)
    for s in (1, -1):
        h = smin(h, sd_ellipsoid(p, (s * 0.145, -0.19, 6.04), (0.085, 0.08, 0.07)), 0.06)   # cheekbone
        h = smin(h, sd_ellipsoid(p, (s * 0.252, 0.03, 6.11), (0.045, 0.085, 0.125)), 0.035)  # ear
        # eye socket
        h = smax(h, -sd_ellipsoid(p, (s * EYE_X, EYE_Y - 0.05, EYE_Z), (0.052, 0.05, 0.021)), 0.012)   # lid opening
    nose = sd_round_cone(p, (0, -0.255, 6.15), (0, -0.335, 5.995), 0.028, 0.05)
    wings = np.minimum(sd_sphere(p, (0.042, -0.29, 5.985), 0.036), sd_sphere(p, (-0.042, -0.29, 5.985), 0.036))
    h = smin(h, smin(nose, wings, 0.03), 0.035)
    lips = np.minimum(sd_ellipsoid(p, (0, -0.268, 5.885), (0.088, 0.04, 0.03)),
                      sd_ellipsoid(p, (0, -0.258, 5.835), (0.078, 0.04, 0.03)))
    h = smin(h, lips, 0.03)
    # mouth line
    h = smax(h, -sd_ellipsoid(p, (0, -0.31, 5.861), (0.07, 0.04, 0.006)), 0.008)
    return h


def sd_eyes(p):
    return np.minimum(sd_sphere(p, (EYE_X, EYE_Y, EYE_Z), 0.046), sd_sphere(p, (-EYE_X, EYE_Y, EYE_Z), 0.046))


def sd_iris(p):
    out = []
    for s in (1, -1):
        c = np.array([s * EYE_X, EYE_Y, EYE_Z])
        # front cap of a sphere a little larger than the eyeball: an iris 0.028 ft across the cap
        out.append(np.maximum(sd_sphere(p, c, 0.049), p[:, 1] - (c[1] - 0.040)))
    return np.minimum(out[0], out[1])


def sd_brows(p):
    out = []
    for s in (1, -1):
        a = np.array([s * 0.035, -0.293, 6.205]); m = np.array([s * 0.095, -0.29, 6.222]); b = np.array([s * 0.15, -0.27, 6.212])
        out.append(smin(sd_round_cone(p, a, m, 0.019, 0.017), sd_round_cone(p, m, b, 0.017, 0.011), 0.01))
    return np.minimum(out[0], out[1])


def hairline(p):
    """Height of the hairline around the head (front higher, temples lower, nape lowest)."""
    y = p[:, 1]
    return 6.06 + 0.34 * smoothstep(0.05, -0.20, y) - 0.10 * smoothstep(0.0, 0.30, y)


def sd_hair(p):
    """Short cut / fade: a thin layer over the skull above the hairline."""
    sk = sd_skull(p)
    layer = np.maximum(sk - 0.028, -(sk + 0.02))
    ears = np.minimum(sd_ellipsoid(p, (0.25, 0.03, 6.11), (0.07, 0.11, 0.15)), sd_ellipsoid(p, (-0.25, 0.03, 6.11), (0.07, 0.11, 0.15)))
    return np.maximum.reduce([layer, hairline(p) - p[:, 2], -ears])


def sd_hair_tall(p):
    """Fuller cut: a rounded volume of hair, thicker toward the crown."""
    h = sd_skull(p) - (0.035 + 0.075 * smoothstep(6.05, 6.55, p[:, 2]))
    ears = np.minimum(sd_ellipsoid(p, (0.25, 0.03, 6.11), (0.07, 0.11, 0.15)), sd_ellipsoid(p, (-0.25, 0.03, 6.11), (0.07, 0.11, 0.15)))
    return np.maximum.reduce([h, hairline(p) - p[:, 2], -(sd_skull(p) + 0.02), -ears])


def sd_beard(p):
    """Short beard and moustache: a layer over the jaw, mouth left open."""
    h = sd_head(p)
    layer = np.maximum(h - 0.016, -(h + 0.012))
    region = np.maximum.reduce([p[:, 2] - (5.99 + 0.12 * smoothstep(-0.12, 0.05, p[:, 1])),   # up to the cheeks / sideburns
                                5.62 - p[:, 2],                                                # under the chin
                                p[:, 1] - 0.12])                                               # not the back of the head
    mouth = sd_ellipsoid(p, (0, -0.30, 5.862), (0.068, 0.12, 0.022))
    nose = sd_ellipsoid(p, (0, -0.30, 5.99), (0.075, 0.1, 0.045))
    return np.maximum.reduce([layer, region, -mouth, -nose])


# ---- torso ----------------------------------------------------------------------
def sd_trunk(p):
    """Rib cage, back, abdomen, pelvis, pecs, glutes and trapezius: what the jersey covers."""
    rib = sd_ellipsoid(p, (0, 0.0, 4.86), (0.53, 0.38, 0.60))
    back = sd_ellipsoid(p, (0, 0.10, 4.90), (0.60, 0.30, 0.46))           # lats: the V taper
    abdo = sd_ellipsoid(p, (0, -0.03, 4.18), (0.43, 0.32, 0.50))
    pelvis = sd_ellipsoid(p, (0, 0.03, 3.66), (0.50, 0.37, 0.36))
    t = smin_all([rib, back, abdo, pelvis], 0.16)
    for s in (1, -1):
        t = smin(t, sd_ellipsoid(p, (s * 0.25, -0.22, 5.03), (0.25, 0.15, 0.19)), 0.08)       # pecs
        t = smin(t, sd_ellipsoid(p, (s * 0.19, 0.22, 3.48), (0.23, 0.19, 0.25)), 0.10)        # glutes
        t = smin(t, sd_round_cone(p, (s * 0.10, 0.06, 5.52), (s * 0.58, 0.05, 5.30), 0.13, 0.10), 0.10)  # trapezius
    return t


def sd_torso(p):
    t = sd_trunk(p)
    for s in (1, -1):
        t = smin(t, sd_ellipsoid(p, (s * 0.70, 0.02, 5.16), (0.19, 0.22, 0.24)), 0.10)        # deltoids
    neck = sd_round_cone(p, (0, 0.04, 5.28), (0, 0.02, 5.96), 0.225, 0.19)
    return smin(t, neck, 0.10)


# ---- limbs ------------------------------------------------------------------------
def _hand_basis(side):
    return np.array([J['armdir_' + side], FWD, J['palm_n_' + side]])


def sd_arms(p):
    parts = []
    for side in 'LR':
        S, E, W, d = (J[k + side] for k in ('shoulder_', 'elbow_', 'wrist_', 'armdir_'))
        up = sd_round_cone(p, S, E, 0.165, 0.125)
        bic = sd_limb_ellipsoid(p, S, E, 0.55, 0.13, 0.14, shift=0.05 * FWD)
        tri = sd_limb_ellipsoid(p, S, E, 0.45, 0.13, 0.13, shift=-0.05 * FWD)
        fore = sd_round_cone(p, E, W + 0.03 * d, 0.125, 0.085)
        brach = sd_limb_ellipsoid(p, E, W, 0.28, 0.13, 0.12)
        parts.append(smin_all([up, bic, tri, fore, brach], 0.05))
    return np.minimum(parts[0], parts[1])


def sd_hands(p):
    parts = []
    for side in 'LR':
        W, d, n = (J[k + side] for k in ('wrist_', 'armdir_', 'palm_n_'))
        Bm = _hand_basis(side)
        wrist = sd_round_cone(p, W - 0.14 * d, W + 0.06 * d, 0.088, 0.085)
        palm = sd_round_box(p, W + PALM_OFF * d, (0.18, 0.15, PALM_HALF), 0.05, Bm)
        fingers = []
        for off, ln in ((0.105, 0.25), (0.036, 0.29), (-0.034, 0.28), (-0.10, 0.22)):
            a = W + (L_PALM - 0.02) * d + off * FWD
            fingers.append(sd_round_cone(p, a, a + ln * d + 0.03 * n, 0.04, 0.033))
        thumb = sd_round_cone(p, J['thumb0_' + side], J['thumb1_' + side], 0.055, 0.04)
        hand = smin(palm, np.minimum.reduce(fingers), 0.025)
        hand = smin(hand, thumb, 0.04)
        parts.append(smin(hand, wrist, 0.05))
    return np.minimum(parts[0], parts[1])


def sd_legs(p, extra=0.0, feet=True):
    out = []
    for side in 'LR':
        s = 1 if side == 'L' else -1
        Hp, K, A, Bf = J['hip_' + side], J['knee_' + side], J['ankle_' + side], J['ball_' + side]
        top = Hp + np.array([s * -0.02, 0.0, 0.18])
        thigh = sd_round_cone(p, top, K, 0.29 + extra, 0.165 + extra)
        quad = sd_limb_ellipsoid(p, top, K, 0.45, 0.20 + extra, 0.20 + extra, shift=0.07 * FWD)
        ham = sd_limb_ellipsoid(p, top, K, 0.40, 0.19 + extra, 0.18 + extra, shift=-0.08 * FWD)
        knee = sd_sphere(p, K + np.array([0, -0.02, 0]), 0.155 + extra)
        shin = sd_round_cone(p, K, A, 0.15 + extra, 0.095 + extra)
        calf = sd_ellipsoid(p, (s * (HIP_X + 0.01), 0.09, 1.42), (0.155 + extra, 0.16 + extra, 0.36))
        leg = smin_all([thigh, quad, ham, knee, shin, calf], 0.06)
        if feet and extra == 0.0:
            leg = smin(leg, sd_round_cone(p, A, Bf + np.array([0, 0, 0.05]), 0.11, 0.08), 0.05)
        out.append(leg)
    return np.minimum(out[0], out[1])


def sd_body(p):
    core = smin_all([sd_torso(p), sd_arms(p), sd_legs(p)], 0.07)
    return smin(core, sd_head(p), 0.06)


# ---- clothing ---------------------------------------------------------------------
def sd_jersey_outer(p):
    t = sd_trunk(p) - 0.045
    hang = sd_ellipsoid(p, (0, 0.03, 4.45), (0.57, 0.43, 1.05))      # hangs straight below the chest
    j = smin(t, hang, 0.20)
    return np.maximum(j, Z_JERSEY_HEM - p[:, 2])


def sd_jersey_cuts(p):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    neck = sd_ellipsoid(p, (0, -0.04, 5.58), (0.235, 0.36, 0.27))
    vneck = np.maximum.reduce([5.12 + 1.4 * np.abs(x) - z, y + 0.10, z - 5.6])   # shallow V at the front
    arm = [sd_ellipsoid(p, (s * 0.70, 0.02, 4.98), (0.27, 0.40, 0.44)) for s in (1, -1)]
    return np.minimum.reduce([neck, vneck, arm[0], arm[1]])


def sd_jersey(p):
    o = sd_jersey_outer(p)
    return np.maximum.reduce([o, -(o + 0.035), -sd_jersey_cuts(p)])


def sd_jersey_trim(p):
    o = sd_jersey_outer(p)
    sh = np.maximum(o - 0.008, -(o + 0.045))
    edge = np.abs(sd_jersey_cuts(p)) - 0.035
    return np.maximum(sh, edge)


def sd_shorts_outer(p):
    band = sd_ellipsoid(p, (0, 0.03, 3.70), (0.58, 0.44, 0.48))
    legs = []
    for s in (1, -1):
        legs.append(sd_round_cone(p, (s * 0.29, 0.03, 3.45), (s * 0.34, 0.00, Z_HEM - 0.05), 0.37, 0.355))
    o = smin(band, np.minimum(legs[0], legs[1]), 0.18)
    gap = sd_round_cone(p, (0, 0.02, Z_CROTCH), (0, 0.0, Z_HEM - 0.2), 0.02, 0.13)
    o = smax(o, -gap, 0.05)
    return np.maximum.reduce([o, p[:, 2] - Z_WAIST, Z_HEM - p[:, 2]])


def sd_shorts(p):
    o = sd_shorts_outer(p)
    return np.maximum(o, -(o + 0.04))


def sd_shorts_trim(p):
    o = sd_shorts_outer(p)
    sh = np.maximum(o - 0.008, -(o + 0.05))
    hem = np.abs(p[:, 2] - (Z_HEM + 0.05)) - 0.05
    band = np.abs(p[:, 2] - (Z_WAIST - 0.07)) - 0.07
    side = np.maximum(np.abs(p[:, 1] - 0.0) - 0.06, 0.32 - np.abs(p[:, 0]))
    return np.maximum(sh, np.minimum.reduce([hem, band, side]))


def sd_socks(p):
    s = sd_legs(p, extra=0.022, feet=False)
    return np.maximum.reduce([s, -(s + 0.03), p[:, 2] - 1.12, 0.50 - p[:, 2]])


def sd_shoe(p):
    p = p - np.array([0.0, 0.0, 0.042])   # sole bottom sits on z = 0
    out = []
    for side in 'LR':
        A = J['ankle_' + side]
        x = A[0]
        shoe = smin_all([
            sd_round_box(p, (x, -0.30, 0.20), (0.20, 0.60, 0.19), 0.15),
            sd_ellipsoid(p, (x, -0.68, 0.15), (0.19, 0.27, 0.14)),
            sd_round_cone(p, A + np.array([0, 0.04, -0.05]), A + np.array([0, 0.05, 0.16]), 0.175, 0.15),
        ], 0.10)
        out.append(np.maximum(shoe, p[:, 2] - 0.64))
    return np.minimum(out[0], out[1])


def sd_soles(p):
    sh = sd_shoe(p)
    sole = np.maximum(sh - 0.026, p[:, 2] - 0.13)
    cap = np.maximum.reduce([sh - 0.020, p[:, 1] + 0.74, p[:, 2] - 0.24])
    heel = np.maximum.reduce([sh - 0.020, -p[:, 1] + 0.05, p[:, 2] - 0.30, np.abs(p[:, 0]) - 0.5])
    return np.minimum.reduce([sole, cap, heel])


def lace_points():
    """Crossing laces on top of each shoe, sitting on the shoe surface."""
    segs = []
    for side in 'LR':
        x = J['ankle_' + side][0]
        for y in np.linspace(-0.60, -0.10, 5):
            for a, b in (((x - 0.09, y + 0.04), (x + 0.09, y - 0.05)), ((x + 0.09, y + 0.04), (x - 0.09, y - 0.05))):
                pts = []
                for (px, py) in (a, b):
                    zs = np.linspace(0.8, 0.05, 400)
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
HEAD_LO, HEAD_HI = (-0.36, -0.42, 5.55), (0.36, 0.42, 6.75)
PIECES = {
    'Body': (sd_body, 'Skin', (-2.70, -0.62, 0.15), (2.70, 0.55, 6.62), 0.0095),
    'Hands': (sd_hands, 'Skin', (-2.80, -0.48, 3.00), (2.80, 0.30, 4.10), 0.005),
    'Eyes': (sd_eyes, 'Eye', (-0.16, -0.26, 6.06), (0.16, -0.12, 6.19), 0.0035),
    'Iris': (sd_iris, 'Iris', (-0.16, -0.26, 6.06), (0.16, -0.12, 6.19), 0.0025),
    'Brows': (sd_brows, 'Brows', (-0.19, -0.33, 6.17), (0.19, -0.24, 6.25), 0.003),
    'Hair': (sd_hair, 'Hair', HEAD_LO, HEAD_HI, 0.0065),
    'HairTall': (sd_hair_tall, 'HairTall', HEAD_LO, (0.36, 0.42, 6.85), 0.0075),
    'Beard': (sd_beard, 'Beard', (-0.32, -0.40, 5.55), (0.32, 0.20, 6.15), 0.0055),
    'Jersey': (sd_jersey, 'Jersey', (-0.95, -0.62, 3.55), (0.95, 0.55, 5.75), 0.0085),
    'JerseyTrim': (sd_jersey_trim, 'Trim', (-0.95, -0.62, 3.55), (0.95, 0.55, 5.75), 0.0065),
    'Shorts': (sd_shorts, 'Shorts', (-0.82, -0.55, 2.05), (0.82, 0.55, 4.10), 0.0085),
    'ShortsTrim': (sd_shorts_trim, 'Trim', (-0.82, -0.55, 2.05), (0.82, 0.55, 4.10), 0.0065),
    'Socks': (sd_socks, 'Socks', (-0.55, -0.25, 0.45), (0.55, 0.30, 1.17), 0.006),
    'Shoes': (sd_shoe, 'Shoes', (-0.55, -1.02, -0.01), (0.55, 0.40, 0.75), 0.0075),
    'Soles': (sd_soles, 'Sole', (-0.55, -1.03, -0.02), (0.55, 0.42, 0.36), 0.006),
    'Laces': (sd_laces, 'Laces', (-0.48, -0.75, 0.25), (0.48, 0.05, 0.75), 0.005),
}
HEAD_PIECES = ('Eyes', 'Iris', 'Brows', 'Hair', 'HairTall', 'Beard')
