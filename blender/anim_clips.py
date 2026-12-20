"""Pose solver and clip library for the player rig (runs inside Blender).

Every clip is described with *pose parameters* (hip offset, spine angles, IK targets for
wrists and ankles, ball position) that are sampled per frame and solved onto the bones:
FK for the spine, analytic two-bone IK for arms and legs, so planted feet never slide and
hands land exactly on the ball. All clips are in place (no root travel) and keyed on every
bone, at 30 fps. Units are feet; the character faces -Y (glTF/three.js +Z).
"""
import bpy, math
from mathutils import Vector, Matrix, Quaternion
import sdf_body as B

FPS = 30
BALL_R = 0.39
D2R = math.pi / 180


def V(*a):
    return Vector(a[0]) if len(a) == 1 else Vector(a)


def Rx(d): return Matrix.Rotation(d * D2R, 3, 'X')
def Ry(d): return Matrix.Rotation(d * D2R, 3, 'Y')
def Rz(d): return Matrix.Rotation(d * D2R, 3, 'Z')


def euler(p=0, r=0, y=0):
    """pitch about X (+ leans forward for upward bones), roll about Y, yaw about Z."""
    return Rz(y) @ Ry(r) @ Rx(p)


def frame(y, xhint):
    y = y.normalized()
    x = (xhint - y * xhint.dot(y)).normalized()
    z = x.cross(y)
    return Matrix((x, y, z)).transposed()


def rot_toward(v, toward, ang):
    """Rotate v toward direction `toward` by ang degrees (in their common plane)."""
    a = v.cross(toward)
    if a.length < 1e-8:
        return v.copy()
    return Matrix.Rotation(ang * D2R, 3, a.normalized()) @ v


# ---------------------------------------------------------------------------
# rest data
J = {k: Vector(v) for k, v in B.J.items()}
SIDES = (('L', 1), ('R', -1))
L_UA, L_FA = B.L_UA, B.L_FA
PALM_OFF, PALM_HALF = B.PALM_OFF, B.PALM_HALF
ANKLE_Z = J['ankle_L'].z
HIP_X = B.HIP_X

# Many targets below were first written for the earlier toy figure (big head, short legs). These
# map them onto this body: heights by body landmark (ankle, knee, hip, waist, chest, chin), across
# and forward a little wider; a crouch scales with leg length, a jump stays a jump.
_TOY_Z = [0.0, 0.42, 1.45, 2.45, 2.55, 3.30, 3.75, 4.15, 4.50, 6.60]
_NEW_Z = [0.0, B.Z_ANKLE, B.Z_KNEE, B.Z_HIPJ, 3.52, 4.30, 4.80, B.Z_CHEST_TOP, 5.75, 6.60]
SXY, SFOOT, LEG = 1.17, 1.12, B.Z_HIPJ / 2.45


def zmap(z):
    for i in range(len(_TOY_Z) - 1):
        if z <= _TOY_Z[i + 1] or i == len(_TOY_Z) - 2:
            a, b, c, d = _TOY_Z[i], _TOY_Z[i + 1], _NEW_Z[i], _NEW_Z[i + 1]
            return c + (z - a) * (d - c) / (b - a)


def T(x, y, z):
    """A point given in toy-figure terms (ball, hands), on this body."""
    return V(x * SXY, y * SXY, zmap(z))


def HO(x, y, z):
    """Hip offset given in toy terms: crouches scale with leg length, jumps do not."""
    return V(x * SXY, y * SXY, z * LEG if z < 0 else z)


def LV(x, y, z):
    """Ankle target given in toy terms: feet spread a little wider; heights are physical
    (ANKLE_Z plus a lift), so they stay."""
    return V(x * SFOOT, y * SFOOT, z)


def stand_ankle(s, x=HIP_X, y=0.05):
    return V(s * x, y, ANKLE_Z)


# ---------------------------------------------------------------------------
# helpers that build parameter dicts
def arm_fk(side, swing=0.0, abd=14.0, elbow=12.0, eo=0.0, wrist=0.0, curl=12.0, thumb=8.0):
    """Arm from joint angles, expressed as a chest-space IK target.
    swing: forward (+) / back (-); abd: away from the body; elbow: flexion;
    eo: rotates the elbow outward; wrist: palm-ward flexion."""
    s = 1 if side == 'L' else -1
    Ra = Rx(-swing) @ Ry(-s * abd) @ Rz(-s * eo)
    e = elbow * D2R
    u = Ra @ V(0, 0, -1)
    w = Ra @ V(0, -math.sin(e), -math.cos(e))
    pole = Ra @ V(0, 1, 0)
    n0 = Ra @ V(-s, 0, 0)
    W = J['shoulder_' + side] + L_UA * u + L_FA * w
    wr = wrist * D2R
    f = w * math.cos(wr) + n0 * math.sin(wr)
    n = n0 * math.cos(wr) - w * math.sin(wr)
    return dict(t=W, pole=pole, f=f, n=n, curl=curl, thumb=thumb, w=0.0, space='chest')


def hand_on(side, ball, n, f, pole=None, space='chest', curl=22.0, thumb=18.0, r=BALL_R):
    """Wrist target so the palm sits on the ball surface. n: palm normal (toward the ball center)."""
    s = 1 if side == 'L' else -1
    n = V(n).normalized(); f = V(f)
    f = (f - n * f.dot(n)).normalized()
    W = V(ball) - n * (r + PALM_HALF) - f * PALM_OFF
    if pole is None:
        pole = V(s * 0.7, 0.4, -0.6)
    # w = 1: the solver places the palm on the ball's *current* position every frame
    return dict(t=W, pole=V(pole), f=f, n=n, curl=curl, thumb=thumb, w=1.0, space=space)


def leg_g(side, x, y, pitch=0.0, yaw=None, kout=0.15):
    """Foot on the ground at (x, y) (flat-foot ankle position); pitch > 0 raises the heel
    on the ball of the foot, pitch < 0 raises the toes on the heel."""
    s = 1 if side == 'L' else -1
    flat = V(x * SFOOT, y * SFOOT, ANKLE_Z)
    if pitch >= 0:
        a = flat + BALL_FROM_ANKLE + Rx(pitch) @ (-BALL_FROM_ANKLE)
    else:
        a = flat + HEEL_FROM_ANKLE + Rx(pitch) @ (-HEEL_FROM_ANKLE)
    return leg(side, a, pitch, yaw, -pitch if pitch > 0 else 0.0, kout=kout)


def leg(side, a=None, pitch=0.0, yaw=None, toe=0.0, pole=None, kout=0.15):
    s = 1 if side == 'L' else -1
    return dict(a=V(a) if a is not None else stand_ankle(s), pitch=pitch,
                yaw=(s * 6.0 if yaw is None else yaw), toe=toe,
                pole=V(pole) if pole is not None else V(s * kout, -1, 0))


def base_pose():
    return dict(hip=HO(0, 0, -0.04), hip_r=V(0, 0, 0), sp=V(0, 0, 0), sp1=V(0, 0, 0), sp2=V(0, 0, 0),
                neck=V(0, 0, 0), head=V(0, 0, 0), clav_L=V(0, 0, 0), clav_R=V(0, 0, 0),
                arm_L=arm_fk('L'), arm_R=arm_fk('R'), leg_L=leg('L'), leg_R=leg('R'),
                ball=dict(p=T(0.6, -0.9, 2.6), s=0.0, space='root'))


def copy_pose(p):
    out = {}
    for k, v in p.items():
        if isinstance(v, dict):
            out[k] = {kk: (vv.copy() if isinstance(vv, Vector) else vv) for kk, vv in v.items()}
        else:
            out[k] = v.copy() if isinstance(v, Vector) else v
    return out


# ---------------------------------------------------------------------------
class Poser:
    def __init__(self, rig):
        self.rig = rig
        self.pb = rig.pose.bones
        self.rest = {b.name: b.matrix_local.copy() for b in rig.data.bones}
        self.r3 = {k: m.to_3x3() for k, m in self.rest.items()}
        self.length = {b.name: b.length for b in rig.data.bones}

    def upd(self):
        bpy.context.view_layer.update()

    def reset(self):
        for p in self.pb:
            p.location = (0, 0, 0); p.rotation_quaternion = (1, 0, 0, 0); p.scale = (1, 1, 1)

    def fk(self, name, R):
        Bm = self.r3[name]
        self.pb[name].rotation_quaternion = (Bm.inverted() @ R @ Bm).to_quaternion()

    def set_world(self, name, R3, head=None, keep_loc=False):
        pb = self.pb[name]
        if head is None:
            head = pb.head.copy()
        pb.matrix = Matrix.Translation(head) @ R3.to_4x4()
        if not keep_loc:
            pb.location = (0, 0, 0)
        self.upd()

    def ik2(self, upper, lowers, target, pole):
        S = self.pb[upper].head.copy()
        a = self.length[upper]
        b = sum(self.length[n] for n in lowers)
        D = target - S
        if upper.startswith('thigh'):
            self.stretch = max(getattr(self, 'stretch', 0.0), D.length / (a + b))
        d = min(max(D.length, abs(a - b) + 1e-3), a + b - 1e-4)
        dh = D.normalized()
        pp = pole - dh * pole.dot(dh)
        if pp.length < 1e-6:
            pp = V(0, -1, 0) - dh * dh.y * -1
        pp.normalize()
        ca = (a * a + d * d - b * b) / (2 * a * d)
        K = S + dh * (a * ca) + pp * (a * math.sqrt(max(0.0, 1 - ca * ca)))
        X = pp.cross(dh).normalized()
        T = S + dh * d
        self.set_world(upper, frame(K - S, X))
        R_low = frame(T - K, X)
        for n in lowers:
            self.set_world(n, R_low)
        return R_low

    def apply(self, P):
        self.reset()
        hr = P['hip_r']
        R_hip = euler(hr.x, hr.y, hr.z)
        self.set_world('hips', R_hip @ self.r3['hips'], head=self.rest['hips'].translation + P['hip'], keep_loc=True)
        for key, bone in (('sp', 'spine'), ('sp1', 'spine1'), ('sp2', 'spine2'), ('neck', 'neck'), ('head', 'head')):
            e = P[key]
            self.fk(bone, euler(e.x, e.y, e.z))
        for side, s in SIDES:
            c = P['clav_' + side]   # (elevation, protraction, unused)
            self.fk('clavicle_' + side, Rz(-s * c.y) @ Ry(-s * c.x))
        self.upd()
        chest_M = self.pb['spine2'].matrix @ self.rest['spine2'].inverted()
        chest_R = chest_M.to_3x3()

        for side, s in SIDES:
            L = P['leg_' + side]
            Rf = Rz(L['yaw']) @ Rx(L['pitch'])
            a = L['a'].copy()
            # ground contact: the heel and the ball of the foot may touch the floor, never sink
            sink = min((a + Rf @ BALL_FROM_ANKLE).z - BALL_Z, (a + Rf @ HEEL_FROM_ANKLE).z)
            if sink < 0:
                a.z -= sink
            toe = L['toe']
            ballp = a + Rf @ BALL_FROM_ANKLE
            tip = ballp + Rz(L['yaw']) @ Rx(L['pitch'] + toe) @ TOE_FROM_BALL
            if tip.z < ballp.z - 1e-4 and ballp.z < BALL_Z + 0.05:
                toe = -L['pitch']           # toes flat on the floor
            # the front of the sole never digs into the floor (heel-up take-offs)
            th = L['pitch'] + toe
            while th > -45 and min(ballp.z + (Rx(th) @ q).z for q in SOLE_TIP) < 0.0:
                th -= 0.5
            toe = th - L['pitch']
            self.ik2('thigh_' + side, ['shin_' + side], a, L['pole'])
            self.set_world('foot_' + side, Rf @ self.r3['foot_' + side])
            self.set_world('toe_' + side, Rz(L['yaw']) @ Rx(L['pitch'] + toe) @ self.r3['toe_' + side])

        bl = P['ball']
        ball_pos = chest_M @ bl['p'] if bl['space'] == 'chest' else bl['p'].copy()

        for side, s in SIDES:
            A = P['arm_' + side]
            if A['space'] == 'chest':
                t, pole, f, n = chest_M @ A['t'], chest_R @ A['pole'], chest_R @ A['f'], chest_R @ A['n']
            else:
                t, pole, f, n = A['t'], A['pole'], A['f'], A['n']
            n = n.normalized(); f = (f - n * f.dot(n)).normalized()
            if A['w'] > 1e-3:
                on = ball_pos - n * (BALL_R + PALM_HALF) - f * PALM_OFF
                t = t.lerp(on, min(1.0, A['w']))
            R_fa = self.ik2('upperarm_' + side, ['forearm_' + side, 'forearm_twist_' + side], t, pole)
            R_hand = frame(f, s * n)
            # split the forearm roll: the twist bone takes half of it
            fa_x = R_fa.col[0]; fa_y = R_fa.col[1]
            hx = R_hand.col[0]
            hx_p = (hx - fa_y * hx.dot(fa_y))
            if hx_p.length > 1e-6:
                hx_p.normalize()
                ang = math.atan2(fa_x.cross(hx_p).dot(fa_y), fa_x.dot(hx_p))
                ang = max(-2.2, min(2.2, ang))
                self.set_world('forearm_twist_' + side, Matrix.Rotation(ang * 0.5, 3, fa_y) @ R_fa)
            self.set_world('hand_' + side, R_hand)
            Hrel = self.r3['hand_' + side].inverted()
            curl_axis = f.cross(n)
            if curl_axis.length > 1e-6:
                curl_axis.normalize()
            else:
                curl_axis = R_hand.col[2]
            Rc = Matrix.Rotation(A['curl'] * D2R, 3, curl_axis)
            self.set_world('fingers_' + side, Rc @ R_hand @ Hrel @ self.r3['fingers_' + side])
            Rt = Matrix.Rotation(A['thumb'] * D2R, 3, curl_axis)
            self.set_world('thumb_' + side, Rt @ R_hand @ Hrel @ self.r3['thumb_' + side])

        pb = self.pb['ball']
        pb.matrix = Matrix.Translation(ball_pos) @ self.r3['ball'].to_4x4()
        sc = max(bl['s'], 1e-4)
        pb.scale = (sc, sc, sc)
        self.upd()


# ---------------------------------------------------------------------------
# keyframed clips: interpolate pose parameters between keys
def _flat(P):
    vals = []
    for k in sorted(P):
        v = P[k]
        if isinstance(v, dict):
            for kk in sorted(v):
                vv = v[kk]
                if isinstance(vv, Vector):
                    vals += list(vv)
                elif isinstance(vv, (int, float)) and kk != 's':
                    vals.append(float(vv))
        else:
            vals += list(v)
    return vals


def _unflat(P, vals):
    out = copy_pose(P)
    i = 0
    for k in sorted(out):
        v = out[k]
        if isinstance(v, dict):
            for kk in sorted(v):
                vv = v[kk]
                if isinstance(vv, Vector):
                    n = len(vv); v[kk] = Vector(vals[i:i + n]); i += n
                elif isinstance(vv, (int, float)) and kk != 's':
                    v[kk] = vals[i]; i += 1
        else:
            n = len(v); out[k] = Vector(vals[i:i + n]); i += n
    return out


def keyed(keys, t):
    """keys: list of (time, pose). Catmull-Rom on parameters; ball scale and spaces step."""
    ts = [k[0] for k in keys]
    if t <= ts[0]:
        return copy_pose(keys[0][1])
    if t >= ts[-1]:
        return copy_pose(keys[-1][1])
    i = max(j for j in range(len(ts)) if ts[j] <= t)
    t0, t1 = ts[i], ts[i + 1]
    u = (t - t0) / (t1 - t0)
    P0, P1 = keys[i][1], keys[i + 1][1]
    f0, f1 = _flat(P0), _flat(P1)
    fm = _flat(keys[i - 1][1]) if i > 0 else f0
    fp = _flat(keys[i + 2][1]) if i + 2 < len(keys) else f1
    tm = ts[i - 1] if i > 0 else t0 - (t1 - t0)
    tp = ts[i + 2] if i + 2 < len(keys) else t1 + (t1 - t0)
    h = t1 - t0
    out = []
    u2, u3 = u * u, u * u * u
    for a, b, c, d in zip(fm, f0, f1, fp):
        m0 = (c - a) / (t1 - tm) * h
        m1 = (d - b) / (tp - t0) * h
        # clamp tangents for monotone segments (avoid overshoot on holds)
        if (c - b) * m0 <= 0: m0 = 0.0
        if (c - b) * m1 <= 0: m1 = 0.0
        out.append((2 * u3 - 3 * u2 + 1) * b + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * c + (u3 - u2) * m1)
    P = _unflat(P0, out)
    P['ball']['s'] = P0['ball']['s']
    for k in ('arm_L', 'arm_R', 'ball'):
        P[k]['space'] = P0[k]['space']
    return P


# ---------------------------------------------------------------------------
# locomotion generator
def smootherstep(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (u * (u * 6 - 15) + 10)


BALL_FROM_ANKLE = J['ball_L'] - J['ankle_L']      # ankle -> ball of foot (rest)
HEEL_FROM_ANKLE = V(0, 0.24, -ANKLE_Z)             # ankle -> heel contact (rest)
TOE_FROM_BALL = J['toe_L'] - J['ball_L']
BALL_Z = J['ball_L'].z
# bottom-front of the sole relative to the ball of the foot (rest), for the floor clamp
SOLE_TIP = [V(0, -0.40, -BALL_Z), V(0, -0.45, -BALL_Z + 0.07)]


def foot_pose(side, along, lateral, lift, pitch, m, toe_follow=True):
    """Ankle position for a foot whose ground point is `along` the move direction m.
    pitch > 0 lifts the heel (pivot on the ball of the foot), pitch < 0 lifts the toes
    (pivot on the heel). Forward-moving feet only use the sagittal axis."""
    s = 1 if side == 'L' else -1
    lat = V(-m.y, m.x, 0) if abs(m.y) > 0.5 else V(0, -1, 0)
    flat = V(s * HIP_X, 0.05, ANKLE_Z) + m * along + lat * lateral
    if abs(m.y) > 0.5:      # forward / backward: pitch about the foot's X axis
        if pitch >= 0:
            ballp = flat + BALL_FROM_ANKLE
            a = ballp + Rx(pitch) @ (-BALL_FROM_ANKLE)
        else:
            heel = flat + HEEL_FROM_ANKLE
            a = heel + Rx(pitch) @ (-HEEL_FROM_ANKLE)
    else:
        ballp = flat + BALL_FROM_ANKLE
        a = ballp + Rx(pitch) @ (-BALL_FROM_ANKLE)
    a.z += lift
    # keep the toes flat on the floor while the heel is up; release them as the foot lifts
    toe = -pitch * min(max(1 - lift / 0.25, 0.0), 1.0) if pitch > 0 else 0.0
    return a, toe


def gait(name, T, v, duty, m=(0, -1, 0), lift=0.3, kick=0.0, bob=0.05, bob_run=False,
         lean=4.0, arm_swing=20.0, elbow=15.0, yaw=6.0, crouch=0.0, stance_off=0.0,
         contact_pitch=-10.0, off_pitch=30.0, swing_pitch=15.0, width=0.27, arms=None,
         kout=0.15, foot_yaw=6.0, lead=0.5, roll=0.0, head_p=None):
    """Cyclic in-place locomotion. v: speed in ft/s along m. lead: phase of the right foot."""
    m = V(m).normalized()
    width, crouch, lift, kick = width * HIP_X / 0.27, crouch * LEG, lift * 1.15, kick * 1.3
    D = v * T * duty                    # ground covered during one stance
    frames = int(round(T * FPS))
    poses = []
    for fi in range(frames + 1):
        ph = (fi / frames) % 1.0
        P = base_pose()
        for side, s in SIDES:
            fph = (ph - (0.0 if side == 'L' else lead)) % 1.0
            if fph < duty:                              # stance
                u = fph / duty
                along = D / 2 - D * u + stance_off
                if u < 0.15:
                    pitch = contact_pitch * (1 - u / 0.15)
                elif u < 0.55:
                    pitch = 0.0
                else:
                    pitch = off_pitch * ((u - 0.55) / 0.45) ** 1.6
                z = 0.0
            else:                                        # swing
                u = (fph - duty) / (1 - duty)
                # Hermite swing: leaves and lands with the stance (ground) velocity, so the
                # foot never skids at toe-off or touchdown
                tan = -v * (1 - duty) * T
                h00, h10 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u
                h01, h11 = -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
                along = h00 * (-D / 2) + h10 * tan + h01 * (D / 2) + h11 * tan + stance_off
                z = lift * math.sin(math.pi * u) ** 1.3 + kick * math.sin(math.pi * min(1, u / 0.7)) ** 2
                if u < 0.5:
                    pitch = off_pitch + (swing_pitch - off_pitch) * smootherstep(u / 0.5)
                else:
                    pitch = swing_pitch + (contact_pitch - swing_pitch) * smootherstep((u - 0.5) / 0.5)
            a, toe = foot_pose(side, along, s * (width - HIP_X) if abs(m.y) > 0.5 else 0.0, z, pitch, m)
            if abs(m.y) <= 0.5:     # sideways: spread the feet apart across the move axis
                a.x = s * width + m.x * along
            P['leg_' + side] = leg(side, a, pitch, s * foot_yaw, toe, kout=kout)
        # hips: bob, sway, yaw
        c = math.cos(4 * math.pi * (ph - duty / 2))
        bz = (-bob * c) if bob_run else (bob * c)
        P['hip'] = HO(0, 0, -crouch + bz - (0.0 if bob_run else bob))
        tw = math.cos(2 * math.pi * ph)
        P['hip_r'] = V(lean * 0.4, roll * math.sin(2 * math.pi * ph), -yaw * tw if abs(m.y) > 0.5 else 0)
        P['sp'] = V(lean * 0.3, 0, 0)
        P['sp1'] = V(lean * 0.3, 0, yaw * 0.4 * tw if abs(m.y) > 0.5 else 0)
        P['sp2'] = V(lean * 0.2, 0, yaw * 0.6 * tw if abs(m.y) > 0.5 else 0)
        P['neck'] = V(-lean * 0.5 if head_p is None else head_p, 0, 0)
        if arms is None:
            for side, s in SIDES:
                sw = arm_swing * (-tw if side == 'L' else tw)
                P['arm_' + side] = arm_fk(side, swing=sw, abd=10, elbow=elbow + 0.25 * abs(sw) * (1 if sw > 0 else 0))
        else:
            arms(P, ph)
        poses.append(P)
    # dir is the travel direction in glTF / three.js axes (x, y up, z forward)
    return dict(name=name, poses=poses, loop=True, speed=abs(v), duty=duty,
                dir=[round(m.x * (1 if v > 0 else -1), 3), 0.0, round(-m.y * (1 if v > 0 else -1), 3)])


# ---------------------------------------------------------------------------
# forward walking and running
#
# The stance foot is pinned to the floor (it moves back at exactly the ground speed); the swing
# leg is driven by thigh and knee angles keyed over the swing, as gait-lab curves give them
# (heel kick up behind, knee drive forward, then the shank swings out and the foot paws back
# into the next contact), so the knee bends and straightens the way a real leg does instead of
# the foot gliding along a fixed arc. The hips drop wherever a stance foot would be out of reach.
L_TH = (J['hip_L'] - J['knee_L']).length
L_SH = (J['knee_L'] - J['ankle_L']).length
HIPS0 = J['hips'].copy()


def _hermite_keys(keys, u):
    """Catmull-Rom through keys [(u, (values...))], u ascending; the ends use one-sided slopes."""
    n = len(keys)
    i = 0
    while i < n - 2 and u > keys[i + 1][0]:
        i += 1
    u0, a = keys[i]; u1, b = keys[i + 1]
    h = u1 - u0
    t = min(max((u - u0) / h, 0.0), 1.0)

    def slope(j, k):
        lo, hi = max(j - 1, 0), min(j + 1, n - 1)
        return (keys[hi][1][k] - keys[lo][1][k]) / (keys[hi][0] - keys[lo][0])
    h00, h10 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t
    h01, h11 = -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    return [h00 * a[k] + h10 * h * slope(i, k) + h01 * b[k] + h11 * h * slope(i + 1, k) for k in range(len(a))]


def _leg_angles(H, A):
    """Sagittal thigh angle (forward of vertical) and knee flexion, degrees, reaching A from H."""
    fwd, down = H.y - A.y, H.z - A.z
    d = min(math.hypot(fwd, down), (L_TH + L_SH) * 0.999)
    beta = math.atan2(fwd, down)
    ca = (L_TH * L_TH + d * d - L_SH * L_SH) / (2 * L_TH * d)
    ck = (L_TH * L_TH + L_SH * L_SH - d * d) / (2 * L_TH * L_SH)
    th = beta + math.acos(min(1.0, max(-1.0, ca)))
    return th / D2R, 180.0 - math.acos(min(1.0, max(-1.0, ck))) / D2R


def _leg_fk(H, th, kn, x):
    t, p = th * D2R, (th - kn) * D2R
    return V(x, H.y - L_TH * math.sin(t) - L_SH * math.sin(p), H.z - L_TH * math.cos(t) - L_SH * math.cos(p))


def stride(name, v, frames, duty, front, swing, crouch, bob, run=True, lean=4.0, yaw=6.0, chest_yaw=None,
           roll=2.0, width=0.30, contact_pitch=-10.0, off_pitch=30.0, foot_yaw=6.0, kout=0.15,
           arm=(0.0, 20.0, 15.0, 10.0), abd=10.0, eo=0.0, curl=12.0, thumb=8.0, arms=None,
           head_p=None, reach=0.985, rise=3.0, fall=2.0, clear=0.07, late=0.93):
    """Forward locomotion at v ft/s, one stride (left and right step) in `frames` frames.
    duty: share of the cycle a foot is on the floor; front: share of the stance length the foot
    lands ahead of the hip; swing: keys (u, thigh, knee, ankle) over the swing, u = 0 at toe-off
    and 1 at touchdown, angles in degrees (ankle: plantar flexion relative to the shank);
    arm: (mean swing, swing amplitude, elbow, extra elbow when forward).
    The swing leaves and meets the floor at the ground speed: just after toe-off the foot still
    moves back (rising at `rise` ft/s), and just before touchdown it is already moving back
    (falling at `fall` ft/s), so it neither pops off nor skids into the plant. Toes keep `clear`
    ft above the floor in mid-swing (the ankle flexes up if they would scuff)."""
    m = V(0, -1, 0)
    Tc = frames / FPS
    D = v * Tc * duty
    F = front * D
    lead = {'L': 0.0, 'R': 0.5}

    def pelvis(ph):
        c = math.cos(4 * math.pi * (ph - duty / 2))
        bz = -bob * c if run else bob * (c - 1)
        tw = math.cos(2 * math.pi * ph)
        return V(0, 0, -crouch + bz), V(lean * 0.35, roll * math.sin(2 * math.pi * ph), -yaw * tw)

    def hip_joint(side, off, hr):
        s = 1 if side == 'L' else -1
        return HIPS0 + off + euler(hr.x, hr.y, hr.z) @ (J['hip_' + side] - HIPS0)

    def stance(side, u):
        s = 1 if side == 'L' else -1
        along = F - D * u
        heel_off = 0.45 if run else 0.6
        if u < 0.2:
            pitch = contact_pitch * (1 - smootherstep(u / 0.2))
        elif u < heel_off:
            pitch = 0.0
        else:
            pitch = off_pitch * ((u - heel_off) / (1 - heel_off)) ** 1.5
        a, toe = foot_pose(side, along, s * (width - HIP_X), 0.0, pitch, m)
        return a, pitch, toe

    # the hips sink where a planted foot would be out of reach (heel strike, toe-off)
    NG = 360
    need = []
    for gi in range(NG):
        ph = gi / NG
        off, hr = pelvis(ph)
        drop = 0.0
        for side, s in SIDES:
            fph = (ph - lead[side]) % 1.0
            if fph >= duty:
                continue
            a, _, _ = stance(side, fph / duty)
            Hj = hip_joint(side, off, hr)
            R = (L_TH + L_SH) * reach
            dxy2 = (Hj.x - a.x) ** 2 + (Hj.y - a.y) ** 2
            zmax = a.z + math.sqrt(max(R * R - dxy2, 0.0))
            drop = max(drop, Hj.z - zmax)
        need.append(drop)
    w = NG // 24                       # widen then smooth, so the dip is gentle and still enough
    wide = [max(need[(gi + k) % NG] for k in range(-w, w + 1)) for gi in range(NG)]
    for _ in range(3):
        wide = [(wide[(gi - 1) % NG] + 2 * wide[gi] + wide[(gi + 1) % NG]) / 4 for gi in range(NG)]
    sm = [sum(wide[(gi + k) % NG] for k in range(-w, w + 1)) / (2 * w + 1) for gi in range(NG)]
    sink = [max(a, b) for a, b in zip(sm, need)]

    def hips(ph):
        off, hr = pelvis(ph)
        g = ph * NG
        i0 = int(g) % NG
        f = g - int(g)
        off = off - V(0, 0, sink[i0] * (1 - f) + sink[(i0 + 1) % NG] * f)
        return off, hr

    cy = yaw * 0.7 if chest_yaw is None else chest_yaw
    chest_pitch = lean
    _said = set()
    poses = []
    for fi in range(frames + 1):
        ph = (fi / frames) % 1.0
        P = base_pose()
        off, hr = hips(ph)
        P['hip'] = off
        P['hip_r'] = hr
        tw = math.cos(2 * math.pi * ph)
        P['sp'] = V(lean * 0.25, 0, 0)
        P['sp1'] = V(lean * 0.25, 0, cy * 0.45 * tw)
        P['sp2'] = V(lean * 0.15, 0, cy * 0.55 * tw)
        P['neck'] = V(-lean * 0.75 if head_p is None else head_p, 0, -cy * 0.6 * tw)
        for side, s in SIDES:
            fph = (ph - lead[side]) % 1.0
            if fph < duty:
                a, pitch, toe = stance(side, fph / duty)
            else:
                u = (fph - duty) / (1 - duty)
                # angles at this foot's toe-off and next touchdown, with the hips as they are then
                ph_to = (lead[side] + duty) % 1.0
                ph_td = lead[side] % 1.0
                o0, r0 = hips(ph_to)
                o1, r1 = hips(ph_td)
                a0, p0, toe0 = stance(side, 1.0)
                a1, p1, toe1 = stance(side, 0.0)
                th0, kn0 = _leg_angles(hip_joint(side, o0, r0), a0)
                th1, kn1 = _leg_angles(hip_joint(side, o1, r1), a1)
                ank0, ank1 = p0 - (kn0 - th0), p1 - (kn1 - th1)
                # one key just after toe-off and one just before touchdown, on the ground-speed line
                sw_t = (1 - duty) * Tc
                ue, ul = 0.08, late
                oe, re_ = hips((ph_to + ue * (1 - duty)) % 1.0)
                ol, rl = hips((ph_td - (1 - ul) * (1 - duty)) % 1.0)
                ae = a0 + V(0, v * ue * sw_t, rise * ue * sw_t)
                al = a1 + V(0, -v * (1 - ul) * sw_t, fall * (1 - ul) * sw_t)
                the, kne = _leg_angles(hip_joint(side, oe, re_), ae)
                thl, knl = _leg_angles(hip_joint(side, ol, rl), al)
                # the foot keeps its world pitch through those two keys (no flap at toe-off,
                # no slap at touchdown)
                keys = [(0.0, (th0, kn0, ank0)), (ue, (the, kne, p0 + 4 - (kne - the)))] + \
                       [(k[0], k[1:]) for k in swing] + \
                       [(ul, (thl, knl, p1 - 2 - (knl - thl))), (1.0, (th1, kn1, ank1))]
                if side not in _said:
                    _said.add(side)
                    print('stride', name, 'toe-off thigh %.0f knee %.0f, touchdown thigh %.0f knee %.0f' % (th0, kn0, th1, kn1))
                th, kn, ank = _hermite_keys(keys, u)
                Hj = hip_joint(side, off, hr)
                x = a0.x + (a1.x - a0.x) * u
                a = _leg_fk(Hj, th, kn, x)
                pitch = kn - th + ank
                # toe clearance: flex the ankle up (toes up) until the toes clear the floor
                # (not in the last part of the swing, where the foot sets up its landing)
                need = BALL_Z + clear * smootherstep(u / 0.15) * (1 - smootherstep((u - 0.7) / 0.2))
                tip = J['toe_L'] - J['ankle_L']
                while pitch > -30 and a.z + (Rx(pitch) @ tip).z < need:
                    pitch -= 1.0
                toe = toe0 * (1 - smootherstep(u / 0.25)) + toe1 * smootherstep((u - 0.8) / 0.2)
            P['leg_' + side] = leg(side, a, pitch, s * foot_yaw, toe, kout=kout)
        if arms is None:
            mean, amp, el, el_fwd = arm
            ta = math.cos(2 * math.pi * (ph - 0.03))
            for side, s in SIDES:
                k = -ta if side == 'L' else ta           # +1: this arm fully forward
                sw = mean - chest_pitch + amp * k
                P['arm_' + side] = arm_fk(side, swing=sw, abd=abd, elbow=el + el_fwd * max(k, 0.0) - 0.3 * el_fwd * max(-k, 0.0),
                                          eo=eo, curl=curl, thumb=thumb)
        else:
            arms(P, ph)
        poses.append(P)
    return dict(name=name, poses=poses, loop=True, speed=abs(v), duty=duty, dir=[0.0, 0.0, 1.0])


# ---------------------------------------------------------------------------
def stance_defense(P, crouch=0.45, width=0.62, lean=22.0):
    P['hip'] = HO(0, 0.08, -crouch)
    P['hip_r'] = V(lean * 0.5, 0, 0)
    P['sp'] = V(lean * 0.3, 0, 0); P['sp1'] = V(lean * 0.2, 0, 0)
    P['neck'] = V(-lean * 0.6, 0, 0)
    for side, s in SIDES:
        P['leg_' + side] = leg(side, LV(s * width, 0.10, ANKLE_Z), 0, s * 12, 0, kout=0.5)
        P['arm_' + side] = arm_fk(side, swing=20, abd=55, elbow=40, eo=10, wrist=-20, curl=5, thumb=20)
    return P


def ball_hold_pose(P, ball, hands=('L', 'R'), space='chest', spread=1.0):
    ball = V(ball)
    for side, s in SIDES:
        if side in hands:
            n = V(-s, 0.15, 0.0)
            P['arm_' + side] = hand_on(side, ball, n, V(0, -0.4, 1.0), space=space)
    P['ball'] = dict(p=ball, s=1.0, space=space)
    return P


def clip_keys(name, keys, loop=False, extra=None):
    dur = keys[-1][0]
    frames = int(round(dur * FPS))
    poses = [keyed(keys, fi / FPS) for fi in range(frames + 1)]
    d = dict(name=name, poses=poses, loop=loop, speed=0.0)
    if extra:
        d.update(extra)
    return d


# ---------------------------------------------------------------------------
def make_clips():
    clips = []

    # --- idle: relaxed breathing, small weight shift -------------------------
    keys = []
    for i, t in enumerate((0.0, 1.0, 2.0)):
        P = base_pose()
        k = 1 if i == 1 else 0
        P['hip'] = HO(0.03 * k, 0, -0.05 - 0.015 * k)
        P['hip_r'] = V(0, -1.5 * k, 0)
        P['sp1'] = V(-1.0 * k, 0.8 * k, 0)
        P['sp2'] = V(-1.5 * k, 0.8 * k, 0)
        P['clav_L'] = V(2 * k, 0, 0); P['clav_R'] = V(2 * k, 0, 0)
        P['head'] = V(-2 * k, 0, 2 * k)
        for side, s in SIDES:
            P['arm_' + side] = arm_fk(side, swing=3 + 2 * k, abd=14, elbow=14 + 4 * k)
        keys.append((t, P))
    clips.append(clip_keys('idle', keys, loop=True))

    # --- defensive ready stance with a small bounce ------------------------------
    keys = []
    for t, b in ((0, 0), (0.25, 1), (0.5, 0), (0.75, 1), (1.0, 0)):
        P = stance_defense(base_pose(), crouch=0.45 + 0.05 * b)
        for side, s in SIDES:
            P['arm_' + side] = arm_fk(side, swing=20 + 4 * b, abd=55 - 3 * b, elbow=40, eo=10, wrist=-20, curl=5, thumb=20)
        keys.append((t, P))
    clips.append(clip_keys('defense', keys, loop=True))

    # --- holding the ball (triple threat) ------------------------------------
    keys = []
    for t, b in ((0, 0), (0.75, 1), (1.5, 0)):
        P = base_pose()
        P['hip'] = HO(0, 0.05, -0.30 - 0.03 * b); P['hip_r'] = V(12, 0, -12)
        P['sp1'] = V(8, 0, 4); P['sp2'] = V(6, 0, 4); P['neck'] = V(-14, 0, 6)
        for side, s in SIDES:
            P['leg_' + side] = leg(side, LV(s * 0.42, 0.05 - s * 0.25, ANKLE_Z), 0, s * 10, kout=0.35)
        ball_hold_pose(P, T(-0.40, -0.80, 2.95 + 0.02 * b))
        keys.append((t, P))
    clips.append(clip_keys('hold', keys, loop=True))

    # --- locomotion ---------------------------------------------------------
    # Forward gaits at five speeds; the replay blends neighbours by speed. Cadence and stride come
    # from gait-lab numbers for a tall athlete: walking ~110-120 steps a minute, jogging ~155,
    # running ~170 and sprinting ~190, with the stride (not the cadence) doing most of the work.
    # swing keys: (u, thigh, knee, ankle)
    walk_arms = dict(abd=8, curl=14, thumb=10)
    clips.append(stride('walk', v=2.5, frames=33, duty=0.63, front=0.45, run=False, crouch=0.02, bob=0.015,
                        lean=3, yaw=5, roll=2.5, width=0.30, contact_pitch=-16, off_pitch=28, reach=0.997,
                        swing=[(0.32, 15, 56, -6), (0.66, 22, 28, -8)], arm=(-6, 13, 14, 12), rise=1.0,
                        fall=1.0, clear=0.13, **walk_arms))
    clips.append(stride('walk_fast', v=4.6, frames=30, duty=0.60, front=0.44, run=False, crouch=0.03, bob=0.03,
                        lean=4, yaw=7, roll=3, width=0.29, contact_pitch=-18, off_pitch=36, reach=0.997,
                        swing=[(0.32, 12, 62, -4), (0.66, 27, 32, -8)], arm=(-8, 20, 16, 18), rise=1.5,
                        fall=1.0, clear=0.13, **walk_arms))
    run_arms = dict(abd=12, eo=6, curl=55, thumb=30)
    jog_kw = dict(v=7.5, frames=23, duty=0.43, front=0.38, crouch=0.14, bob=0.09, lean=8, yaw=9, roll=3,
                  width=0.22, contact_pitch=-6, off_pitch=38,
                  swing=[(0.50, 14, 95, 15), (0.78, 36, 60, 2)])
    clips.append(stride('jog', arm=(-8, 26, 82, 18), **jog_kw, **run_arms))
    clips.append(stride('run', v=12.5, frames=21, duty=0.31, front=0.36, crouch=0.17, bob=0.10, lean=12, yaw=11,
                        roll=3, width=0.19, contact_pitch=-2, off_pitch=44,
                        swing=[(0.45, 16, 112, 20), (0.76, 48, 72, 6)],
                        arm=(-9, 36, 85, 20), **run_arms))
    clips.append(stride('sprint', v=18.0, frames=19, duty=0.255, front=0.34, crouch=0.17, bob=0.10, lean=16, yaw=13,
                        roll=3, width=0.17, contact_pitch=6, off_pitch=52,
                        swing=[(0.42, 20, 128, 22), (0.74, 64, 86, 10)],
                        arm=(-6, 48, 88, 22), **run_arms))

    def backpedal_arms(P, ph):
        tw = math.cos(2 * math.pi * ph)
        for side, s in SIDES:
            sw = 14 * (-tw if side == 'L' else tw)
            P['arm_' + side] = arm_fk(side, swing=10 + sw, abd=28, elbow=50, eo=8, wrist=-10)
    clips.append(gait('backpedal', T=0.50, v=-6.0, duty=0.45, lift=0.22, bob=0.04, bob_run=True,
                      lean=12, yaw=5, crouch=0.28, stance_off=-0.05, contact_pitch=18, off_pitch=12,
                      swing_pitch=20, arms=backpedal_arms, kout=0.3, head_p=-8))

    def slide_arms(P, ph):
        b = math.cos(4 * math.pi * ph)
        for side, s in SIDES:
            P['arm_' + side] = arm_fk(side, swing=18, abd=60 + 4 * b, elbow=38, eo=10, wrist=-20, curl=5, thumb=20)
        P['sp'] = V(8, 0, 0); P['sp1'] = V(6, 0, 0); P['neck'] = V(-14, 0, 0)
    # the foot on the side of travel leads, the trailing foot follows (they never cross)
    for nm, mx, ld in (('slide_left', 1, 0.22), ('slide_right', -1, 0.78)):
        clips.append(gait(nm, T=0.44, v=5.0, duty=0.58, m=(mx, 0, 0), lift=0.14, bob=0.035, bob_run=True,
                          lean=24, yaw=0, crouch=0.42, width=0.64, contact_pitch=6, off_pitch=14,
                          swing_pitch=6, arms=slide_arms, kout=0.55, foot_yaw=10, lead=ld))

    # --- dribbling in place ---------------------------------------------------
    def dribble_at(P, ph, top, floor_pt, hand_side='R'):
        s = 1 if hand_side == 'L' else -1
        c = abs(math.cos(math.pi * ph))
        ball = floor_pt.lerp(top, c)
        ball.z = BALL_R + (top.z - BALL_R) * c
        P['ball'] = dict(p=ball, s=1.0, space='root')
        palm_top = top.z + BALL_R + PALM_HALF
        dz = 0.50 * (1 - math.cos(2 * math.pi * ph)) / 2
        hz = palm_top - dz
        contact = ball.z + BALL_R + PALM_HALF
        hz = max(hz, contact) if ph < 0.18 or ph > 0.82 else hz
        push = 25 * math.sin(2 * math.pi * ph)
        n = V(0, 0, -1)
        f = rot_toward(V(0, -1, 0), V(0, 0, -1), 20 + push)
        n = rot_toward(n, V(0, 1, 0), 20 + push)
        hx = top.lerp(floor_pt, 0.15 * dz / 0.50)
        W = V(hx.x, hx.y, hz) - f * PALM_OFF     # palm center rides on top of the ball
        P['arm_' + hand_side] = dict(t=W, pole=V(s * 0.6, 0.6, -0.3), f=f, n=n, curl=15, thumb=20, w=0.0, space='root')
        return P

    def dribble_pose(ph):
        P = base_pose()
        P['hip'] = HO(0, 0.08, -0.40); P['hip_r'] = V(16, 0, 10)
        P['sp'] = V(6, 0, 0); P['sp1'] = V(6, 0, -6); P['sp2'] = V(4, 0, -4); P['neck'] = V(-18, 0, -8)
        for side, s in SIDES:
            P['leg_' + side] = leg(side, LV(s * 0.50, 0.05 + s * 0.22, ANKLE_Z), 0, s * 12, kout=0.4)
        P['arm_L'] = arm_fk('L', swing=35, abd=35, elbow=55, eo=10, wrist=-15, curl=8)
        return dribble_at(P, ph, T(-0.62, -0.62, 2.45), V(-0.70 * SXY, -0.80 * SXY, BALL_R))
    poses = [dribble_pose((fi / 18) % 1) for fi in range(19)]
    clips.append(dict(name='dribble', poses=poses, loop=True, speed=0.0, ball_free=True))

    def run_dribble_arms(P, ph):
        tw = math.cos(2 * math.pi * ph)
        P['arm_L'] = arm_fk('L', swing=-30 * tw, abd=12, elbow=75)
        dribble_at(P, ph, T(-0.55, -1.05, 2.55), V(-0.62 * SXY, -1.75 * SXY, BALL_R))
    clips.append(stride('dribble_run', arms=run_dribble_arms, **jog_kw) | {'ball_free': True})

    # --- jump shot: two hands up to a set point above the forehead, shooting hand under the
    # ball, guide hand on its side; jump, release near the top with the arm extended, gooseneck
    def shot_keys(jump=True):
        keys = []
        def P0():
            P = base_pose()
            for side, s in SIDES:
                P['leg_' + side] = leg(side, LV(s * 0.36, 0.05 - s * 0.06, ANKLE_Z), 0, s * 8, kout=0.25)
            return P
        def set_hands(P, ball, cock=1.0):
            ball = V(ball)
            P['arm_R'] = hand_on('R', ball, V(0.12, -0.30, 1), V(0, 0.45 + 0.5 * cock, 0.55),
                                 pole=V(-0.35, 0.1, -1), curl=20, thumb=25)
            P['arm_L'] = hand_on('L', ball, V(-1, 0.05, 0.15), V(0, -0.25, 1),
                                 pole=V(0.9, 0.3, -0.6), curl=12, thumb=20)
            P['ball'] = dict(p=ball, s=1.0, space='chest')
        dip = 0.28 if jump else 0.45
        # gather: two hands, ball at the belly; dip
        P = P0(); P['hip'] = HO(0, 0.04, -0.25); P['hip_r'] = V(10, 0, 0); P['neck'] = V(-10, 0, 0)
        ball_hold_pose(P, T(-0.15, -0.80, 3.05)); keys.append((0.0, P))
        P = P0(); P['hip'] = HO(0, 0.08, -0.55); P['hip_r'] = V(18, 0, 0); P['sp1'] = V(4, 0, 0); P['neck'] = V(-18, 0, 0)
        ball_hold_pose(P, T(-0.25, -0.82, 2.90)); keys.append((dip, P))
        # rise: ball up the body to the set point, in front of and just above the forehead
        tj = dip + 0.22
        P = P0(); P['hip'] = HO(0, 0.02, -0.12); P['hip_r'] = V(2, 0, 0); P['neck'] = V(-8, 0, 0)
        P['clav_R'] = V(10, 0, 0); P['clav_L'] = V(6, 0, 0)
        set_hands(P, V(-0.22, -0.66, 6.50))
        for side, s in SIDES:
            P['leg_' + side] = leg_g(side, s * 0.36, 0.05 - s * 0.06, 20, s * 8, kout=0.25)
        keys.append((tj, P))
        # top of the jump (or up on the toes for a free throw)
        up = 1.05 if jump else 0.0
        rel = tj + (0.24 if jump else 0.30)
        P = P0(); P['hip'] = HO(0, 0.0, up if jump else 0.05); P['hip_r'] = V(-2, 0, 0); P['neck'] = V(-10, 0, 0)
        P['clav_R'] = V(16, 0, 0); P['clav_L'] = V(10, 0, 0)
        set_hands(P, V(-0.26, -0.74, 6.95), 0.6)
        for side, s in SIDES:
            if jump:
                P['leg_' + side] = leg(side, LV(s * 0.34, 0.12 - s * 0.06, ANKLE_Z + up + 0.10), 35, s * 6, 0, kout=0.2)
            else:
                P['leg_' + side] = leg_g(side, s * 0.36, 0.05 - s * 0.06, 32, s * 8, kout=0.2)
        keys.append((rel - 0.06, P))
        P = copy_pose(P); P['arm_L'] = arm_fk('L', swing=125, abd=30, elbow=35, wrist=0, curl=12)
        P['arm_R'] = hand_on('R', V(-0.30, -0.86, 7.35), V(0.1, -0.45, 1), V(0, 0.2, 0.7), pole=V(-0.35, 0.1, -1), curl=22, thumb=25)
        P['ball'] = dict(p=V(-0.30, -0.86, 7.35), s=0.0, space='chest'); keys.append((rel, P))
        # follow-through: arm extended up and out, wrist snapped down
        P = copy_pose(P)
        P['hip'] = HO(0, 0.0, up * 0.98 if jump else 0.06)
        P['arm_R'] = arm_fk('R', swing=158, abd=14, elbow=6, wrist=75, curl=40, thumb=20)
        P['arm_L'] = arm_fk('L', swing=118, abd=32, elbow=30, wrist=5, curl=10)
        P['ball'] = dict(p=V(-0.34, -1.25, 7.85), s=0.0, space='chest')
        keys.append((rel + 0.05, P))
        tl = rel + (0.28 if jump else 0.30)
        if jump:
            P = copy_pose(P); P['hip'] = HO(0, 0.02, 0.10)
            for side, s in SIDES:
                P['leg_' + side] = leg_g(side, s * 0.37, 0.02 - s * 0.06, 28, s * 8, kout=0.25)
            keys.append((tl - 0.07, P))
        P = copy_pose(P); P['hip'] = HO(0, 0.05, -0.38 if jump else -0.08); P['hip_r'] = V(12 if jump else 3, 0, 0)
        P['neck'] = V(-12, 0, 0)
        for side, s in SIDES:
            P['leg_' + side] = leg(side, LV(s * 0.38, 0.0 - s * 0.06, ANKLE_Z), 0, s * 8, kout=0.3)
        P['arm_R'] = arm_fk('R', swing=140, abd=16, elbow=15, wrist=70, curl=40)
        keys.append((tl, P))
        P = copy_pose(P); P['hip'] = HO(0, 0, -0.05); P['hip_r'] = V(0, 0, 0); P['neck'] = V(0, 0, 0)
        P['arm_R'] = arm_fk('R', swing=60, abd=18, elbow=40, wrist=30, curl=20)
        P['arm_L'] = arm_fk('L', swing=25, abd=18, elbow=30)
        keys.append((tl + 0.35, P))
        keys.append((tl + 0.75, base_pose()))
        return keys, rel
    keys, rel = shot_keys(True)
    clips.append(clip_keys('jumpshot', keys, extra=dict(release=round(rel, 3))))
    keys, rel = shot_keys(False)
    clips.append(clip_keys('freethrow', keys, extra=dict(release=round(rel, 3))))

    # --- layup (right hand, off the left foot) ---------------------------------
    keys = []
    P = base_pose(); P['hip'] = HO(0, 0, -0.18); P['hip_r'] = V(10, 0, 0)
    P['leg_R'] = leg_g('R', -0.27, -0.60, -8); P['leg_L'] = leg_g('L', 0.27, 0.55, 30)
    ball_hold_pose(P, T(-0.20, -0.80, 3.10)); keys.append((0.0, P))
    P = copy_pose(P); P['hip'] = HO(0, 0, -0.30)
    P['leg_R'] = leg_g('R', -0.27, 0.55, 30); P['leg_L'] = leg_g('L', 0.27, -0.65, -10)
    ball_hold_pose(P, T(-0.10, -0.80, 3.25)); keys.append((0.30, P))
    # plant left, gather, drive right knee
    P = copy_pose(P); P['hip'] = HO(0, 0.05, -0.45); P['hip_r'] = V(16, 0, 0)
    P['leg_L'] = leg_g('L', 0.27, -0.10, 0); P['leg_R'] = leg('R', LV(-0.27, 0.30, ANKLE_Z + 0.45), 30)
    ball_hold_pose(P, T(-0.30, -0.82, 3.55)); keys.append((0.52, P))
    # takeoff and rise: right knee up, ball carried up on the right, left hand on it
    P = copy_pose(P); P['hip'] = HO(0, 0, 0.75); P['hip_r'] = V(-4, 0, 0); P['neck'] = V(-10, 0, 0)
    P['leg_L'] = leg('L', LV(0.27, 0.40, ANKLE_Z + 0.45), 40, toe=0)
    P['leg_R'] = leg('R', LV(-0.30, -0.75, ANKLE_Z + 1.75), 25)
    P['clav_R'] = V(14, 0, 0)
    bl = V(-0.40, -0.80, 6.70)
    P['arm_R'] = hand_on('R', bl, V(0.12, -0.25, 1), V(0, 0.3, 0.6), pole=V(-0.35, 0.1, -1))
    P['arm_L'] = hand_on('L', bl, V(-1, 0.05, 0.1), V(0, -0.2, 1), pole=V(0.9, 0.3, -0.6), curl=12)
    P['ball'] = dict(p=bl, s=1.0, space='chest'); keys.append((0.80, P))
    P = copy_pose(P); P['hip'] = HO(0, 0, 0.90)
    P['arm_L'] = arm_fk('L', swing=75, abd=35, elbow=55)
    bl = V(-0.46, -0.92, 7.30)
    P['arm_R'] = hand_on('R', bl, V(0.1, -0.35, 1), V(0, 0.25, 0.7), pole=V(-0.35, 0.1, -1))
    P['ball'] = dict(p=bl, s=0.0, space='chest')
    keys.append((0.90, P))
    P = copy_pose(P); P['hip'] = HO(0, 0, 0.95)
    P['arm_R'] = arm_fk('R', swing=162, abd=20, elbow=5, wrist=45, curl=30)
    P['arm_L'] = arm_fk('L', swing=60, abd=35, elbow=40)
    P['ball'] = dict(p=V(-0.5, -1.2, 7.9), s=0.0, space='chest'); keys.append((0.95, P))
    P = copy_pose(P); P['hip'] = HO(0, 0.05, -0.40); P['hip_r'] = V(12, 0, 0)
    P['leg_L'] = leg('L', LV(0.36, 0.0, ANKLE_Z), 0, kout=0.3); P['leg_R'] = leg('R', LV(-0.36, -0.10, ANKLE_Z), 0, kout=0.3)
    P['arm_R'] = arm_fk('R', swing=60, abd=20, elbow=40); P['arm_L'] = arm_fk('L', swing=30, abd=20, elbow=40)
    keys.append((1.30, P))
    keys.append((1.75, base_pose()))
    clips.append(clip_keys('layup', keys, extra=dict(release=0.9)))

    # --- chest pass -------------------------------------------------------------
    keys = []
    P = base_pose(); P['hip'] = HO(0, 0.04, -0.22); P['hip_r'] = V(8, 0, 0)
    ball_hold_pose(P, T(0, -0.72, 3.45)); keys.append((0.0, P))
    P = copy_pose(P); P['hip'] = HO(0, 0.0, -0.30)
    P['leg_L'] = leg_g('L', 0.30, -0.55, -6); P['leg_R'] = leg_g('R', -0.27, 0.35, 18)
    ball_hold_pose(P, T(0, -0.62, 3.40)); keys.append((0.20, P))
    # push: hands drive the ball forward, thumbs turn down
    P = copy_pose(P); P['hip_r'] = V(14, 0, 0); P['sp1'] = V(6, 0, 0)
    ball_hold_pose(P, T(0, -1.35, 3.62)); keys.append((0.31, P))
    P = copy_pose(P); P['ball']['s'] = 0.0; keys.append((0.33, P))
    P = copy_pose(P)
    for side, s in SIDES:
        P['arm_' + side] = arm_fk(side, swing=88, abd=12, elbow=4, eo=-30, wrist=-25, curl=5, thumb=30)
    P['ball'] = dict(p=T(0, -2.0, 3.75), s=0.0, space='chest'); keys.append((0.40, P))
    P = copy_pose(P); keys.append((0.52, P))
    keys.append((0.95, base_pose()))
    clips.append(clip_keys('pass', keys, extra=dict(release=0.32)))

    # --- rebound ----------------------------------------------------------------
    keys = []
    def reb_legs(P, up=0.0, wide=0.45, pitch=0.0):
        for side, s in SIDES:
            P['leg_' + side] = leg(side, LV(s * wide, 0.05, ANKLE_Z + up), pitch, s * 10, kout=0.4)
    P = base_pose(); P['hip'] = HO(0, 0.08, -0.30); P['hip_r'] = V(14, 0, 0); P['neck'] = V(-20, 0, 0); reb_legs(P)
    for side, s in SIDES:
        P['arm_' + side] = arm_fk(side, swing=70, abd=30, elbow=60, wrist=-10)
    keys.append((0.0, P))
    P = copy_pose(P); P['hip'] = HO(0, 0.10, -0.62); P['hip_r'] = V(22, 0, 0); keys.append((0.28, P))
    P = copy_pose(P); P['hip'] = HO(0, 0, 1.15); P['hip_r'] = V(-4, 0, 0); P['neck'] = V(-10, 0, 0)
    reb_legs(P, up=1.18, wide=0.36, pitch=40)
    for side, s in SIDES:
        P['clav_' + side] = V(16, 0, 0)
        P['arm_' + side] = arm_fk(side, swing=160, abd=24, elbow=10, wrist=10, curl=20)
    keys.append((0.62, P))
    P = copy_pose(P); P['hip'] = HO(0, 0, 1.12)
    ball_hold_pose(P, V(0, -0.62, 7.25))
    P['clav_L'] = V(14, 0, 0); P['clav_R'] = V(14, 0, 0)
    keys.append((0.70, P))
    P = copy_pose(P); P['hip'] = HO(0, 0.10, -0.55); P['hip_r'] = V(20, 0, 0); P['neck'] = V(-12, 0, 0)
    P['clav_L'] = V(0, 0, 0); P['clav_R'] = V(0, 0, 0)
    reb_legs(P, wide=0.55)
    ball_hold_pose(P, T(0, -0.78, 3.85))
    for side, s in SIDES:
        P['arm_' + side]['pole'] = V(s * 1.0, 0.3, -0.2)
    keys.append((0.98, P))
    P = copy_pose(P); P['hip'] = HO(0, 0.06, -0.32); P['hip_r'] = V(12, 0, 0); keys.append((1.40, P))
    clips.append(clip_keys('rebound', keys, extra=dict(catch=0.70)))

    # --- celebrate (fist pump) ---------------------------------------------------
    keys = []
    for t, k in ((0, 0), (0.2, 1), (0.4, 0), (0.6, 1), (0.8, 0)):
        P = base_pose(); P['hip'] = HO(0, 0, -0.10 + 0.20 * k); P['neck'] = V(-12 * k, 0, 0)
        for side, s in SIDES:
            P['leg_' + side] = leg(side, LV(s * 0.34, 0.05, ANKLE_Z + 0.42 * k), 25 * k, kout=0.2)
        P['arm_R'] = arm_fk('R', swing=150 + 15 * k, abd=26, elbow=60 - 40 * k, curl=80, thumb=60)
        P['arm_L'] = arm_fk('L', swing=20, abd=25, elbow=70, curl=80, thumb=60)
        keys.append((t, P))
    clips.append(clip_keys('celebrate', keys, loop=True))
    return clips


# ---------------------------------------------------------------------------
def bake(rig, clip, poser):
    act = bpy.data.actions.new(clip['name'])
    act.use_fake_user = True
    rig.animation_data_create()
    rig.animation_data.action = act
    prev = {}
    for fi, P in enumerate(clip['poses']):
        poser.apply(P)
        for pb in rig.pose.bones:
            q = pb.rotation_quaternion.copy()
            if pb.name in prev and prev[pb.name].dot(q) < 0:
                q.negate()
            pb.rotation_quaternion = q
            prev[pb.name] = q
            pb.keyframe_insert('rotation_quaternion', frame=fi)
            if pb.name in ('hips', 'ball'):
                pb.keyframe_insert('location', frame=fi)
            if pb.name == 'ball':
                pb.keyframe_insert('scale', frame=fi)
    for fc in act.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'
    act.use_frame_range = True
    act.frame_start, act.frame_end = 0, len(clip['poses']) - 1
    return act


def build_all(rig):
    body = rig.children[0] if rig.children else None
    am = body.modifiers.get('Armature') if body else None
    if am:
        am.show_viewport = False      # faster: skip skinning while baking
    poser = Poser(rig)
    clips = make_clips()
    meta = {'units': 'feet', 'fps': FPS, 'forward': '+Z', 'height': B.H, 'ballRadius': BALL_R, 'clips': {}}
    for c in clips:
        poser.stretch = 0.0
        act = bake(rig, c, poser)
        if c.get('speed'):
            print('leg reach', c['name'], round(poser.stretch, 3))
        info = {'duration': round((len(c['poses']) - 1) / FPS, 4), 'loop': c['loop']}
        if c.get('speed'):
            info['speed'] = round(c['speed'], 3)
        for k in ('release', 'catch', 'dir', 'ball_free', 'duty'):
            if k in c:
                info[k] = c[k]
        meta['clips'][c['name']] = info
        print('baked', c['name'], len(c['poses']), 'frames')
    if am:
        am.show_viewport = True
    rig.animation_data.action = bpy.data.actions['idle']
    return meta
