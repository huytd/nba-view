"""Build the arena in Blender and export it as glTF.

    blender -b --factory-startup -P blender/build_court.py -- [--preview DIR]

Court coordinates (feet): center court at the origin, the length along X (baselines at
x = +/-47), the width along Y (sidelines at y = +/-25), Z up. Exported Y-up, so in three.js
x stays x and Blender y becomes -z. The replay page maps tracking data with
three.x = x - 47 and three.z = y - 25, which lines up with this court.
Outputs: blender/court.blend, site/assets/court.glb
"""
import bpy, bmesh, sys, os, math, random
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rtools

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
PREVIEW = argv[argv.index('--preview') + 1] if '--preview' in argv else None
TEX = os.path.join(ROOT, 'build', 'court_tex')
rnd = random.Random(11)


def srgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c] + [1]


MATS = {}


def mat(name, hexc='ffffff', rough=0.5, metal=0.0, image=None, emit=0.0, alpha=1.0, alpha_image=False):
    if name in MATS:
        return MATS[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = srgb(hexc)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    if image:
        img = bpy.data.images.load(os.path.join(TEX, image))
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = img
        nt.links.new(t.outputs['Color'], b.inputs['Base Color'])
        if emit:
            nt.links.new(t.outputs['Color'], b.inputs['Emission Color'])
        if alpha_image:
            nt.links.new(t.outputs['Alpha'], b.inputs['Alpha'])
    elif emit:
        b.inputs['Emission Color'].default_value = srgb(hexc)
    if emit:
        b.inputs['Emission Strength'].default_value = emit
    if alpha < 1 or alpha_image:
        b.inputs['Alpha'].default_value = alpha
        m.surface_render_method = 'BLENDED'
    MATS[name] = m
    return m


def to_palette(ob, name, rough=0.7):
    """Replace an object's materials by one material with a small palette texture: every face's
    UVs point at the texel holding its old material's base colour. A crowd of many-coloured parts
    becomes a single draw call in three.js, at no extra vertex data (the UVs exist anyway; they
    are constant per face, so lookups never blend neighbouring colours)."""
    me = ob.data
    cols = [tuple(m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value) for m in me.materials]
    S = 16
    assert len(cols) <= S * S
    to_srgb = lambda c: (c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055)
    px = [0.0] * (S * S * 4)
    for k, c in enumerate(cols):
        i = ((k // S) * S + k % S) * 4
        px[i:i + 4] = [to_srgb(c[0]), to_srgb(c[1]), to_srgb(c[2]), 1.0]
    img = bpy.data.images.new(name, S, S)
    img.pixels = px
    path = os.path.join(TEX, name + '.png')
    img.filepath_raw = path; img.file_format = 'PNG'; img.save()
    uv = me.uv_layers.active or me.uv_layers.new(name='UVMap')
    for p in me.polygons:
        k = p.material_index
        u, v = (k % S + 0.5) / S, (k // S + 0.5) / S
        for li in p.loop_indices:
            uv.data[li].uv = (u, v)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes['Principled BSDF']
    b.inputs['Roughness'].default_value = rough
    t = nt.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(path); t.interpolation = 'Closest'
    nt.links.new(t.outputs['Color'], b.inputs['Base Color'])
    me.materials.clear()
    me.materials.append(m)
    for p in me.polygons:
        p.material_index = 0
    return ob


def link(ob):
    bpy.context.scene.collection.objects.link(ob)
    return ob


def activate(ob):
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)


def apply_all(ob):
    activate(ob)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    for m in list(ob.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)


def rbox(name, center, size, radius=0.0, segs=3, material=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    ob = bpy.context.object; ob.name = name
    ob.scale = size
    if radius > 0:
        bv = ob.modifiers.new('bv', 'BEVEL'); bv.width = radius; bv.segments = segs
        bv.limit_method = 'NONE'
    apply_all(ob)
    if radius > 0:
        for p in ob.data.polygons:
            p.use_smooth = True
        ob.data.set_sharp_from_angle(angle=math.radians(40))
    if material:
        ob.data.materials.append(material)
    return ob


def cyl(name, center, r, depth, verts=32, material=None, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=depth, vertices=verts, location=center, rotation=rot)
    ob = bpy.context.object; ob.name = name
    apply_all(ob)
    for p in ob.data.polygons:
        p.use_smooth = True
    ob.data.set_sharp_from_angle(angle=math.radians(40))
    if material:
        ob.data.materials.append(material)
    return ob


def join(name, obs):
    obs = [o for o in obs if o]
    bpy.ops.object.select_all(action='DESELECT')
    for o in obs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]
    bpy.ops.object.join()
    o = bpy.context.object
    o.name = name; o.data.name = name
    return o


def mesh_from(name, verts, faces, uvs=None, material=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    if uvs is not None:
        uv = me.uv_layers.new(name='UVMap')
        for p in me.polygons:
            for li, vi in zip(p.loop_indices, p.vertices):
                uv.data[li].uv = uvs[vi] if not isinstance(uvs, dict) else uvs[(p.index, vi)]
    me.update()
    ob = link(bpy.data.objects.new(name, me))
    if material:
        me.materials.append(material)
    return ob


# ---------------------------------------------------------------------------
def floor():
    bpy.ops.mesh.primitive_plane_add(size=1)
    f = bpy.context.object; f.name = 'Floor'
    f.scale = (94, 50, 1); apply_all(f)
    f.data.materials.append(mat('Floor', 'ffffff', 0.28, image='floor.jpg'))
    # apron: ring from the court edge out to the stands, same height
    xo, yo = 66, 42
    v = [(-47, -25, 0), (47, -25, 0), (47, 25, 0), (-47, 25, 0),
         (-xo, -yo, 0), (xo, -yo, 0), (xo, yo, 0), (-xo, yo, 0)]
    faces = [(4, 5, 1, 0), (5, 6, 2, 1), (6, 7, 3, 2), (7, 4, 0, 3)]
    uvs = [((x + xo) / (2 * xo), (y + yo) / (2 * yo)) for x, y, _ in v]     # see make_textures.apron
    mesh_from('Apron', v, faces, uvs=uvs, material=mat('Apron', 'ffffff', 0.32, image='apron.jpg'))
    # under-floor ground so nothing shows through gaps
    rbox('ArenaFloor', (0, 0, -0.6), (260, 200, 1.0), material=mat('ArenaFloor', '15171c', 0.9))


def hoop(s):
    """s = +1 for the basket at x = +41.75, -1 for x = -41.75."""
    hx = s * 41.75
    tag = 'R' if s > 0 else 'L'     # by screen side in the default broadcast view
    pad = mat('Pad', '1f4496', 0.55)
    steel = mat('Steel', '2b3240', 0.45, 0.6)
    white = mat('BoardLines', 'ffffff', 0.4)
    parts = []
    # base and post (padded)
    parts.append(rbox('base', (s * 52.5, 0, 1.55), (6.0, 5.2, 3.1), 0.35, 3, pad))
    parts.append(rbox('post', (s * 51.0, 0, 7.6), (1.3, 1.5, 9.6), 0.25, 3, pad))
    parts.append(rbox('post_top', (s * 51.0, 0, 12.6), (1.0, 1.1, 0.9), 0.12, 2, steel))
    # arm: from the post top to the frame behind the backboard
    a, b = Vector((s * 50.8, 0, 12.3)), Vector((s * 43.6, 0, 11.6))
    arm = rbox('arm', (a + b) / 2, ((a - b).length, 0.6, 0.55), 0.08, 2, steel)
    arm.rotation_euler = (0, -math.atan2(b.z - a.z, abs(b.x - a.x)) * s * -1, 0)
    apply_all(arm); parts.append(arm)
    a2, b2 = Vector((s * 50.6, 0, 8.8)), Vector((s * 45.5, 0, 11.5))
    brace = rbox('brace', (a2 + b2) / 2, ((a2 - b2).length, 0.35, 0.35), 0.05, 2, steel)
    brace.rotation_euler = (0, math.atan2(b2.z - a2.z, abs(b2.x - a2.x)) * s * -1, 0)
    apply_all(brace); parts.append(brace)
    # frame behind the glass
    parts.append(rbox('frame_v', (s * 43.45, 0, 11.25), (0.25, 0.3, 3.2), 0.04, 2, steel))
    parts.append(rbox('frame_h', (s * 43.45, 0, 11.6), (0.25, 4.0, 0.3), 0.04, 2, steel))
    # padding along the bottom and lower sides of the board
    parts.append(rbox('board_pad_b', (s * 43.06, 0, 9.40), (0.36, 6.12, 0.22), 0.08, 3, pad))
    for yy in (-3.04, 3.04):
        parts.append(rbox('board_pad_s', (s * 43.06, yy, 10.0), (0.36, 0.14, 1.2), 0.06, 2, pad))
    # board markings on the front face: border and shooter's square (2 in lines)
    lw = 2 / 12
    fx = s * 43.0 - s * 0.012
    for (yc, zc, wy, hz) in ((0, 13.0 - lw / 2, 6, lw), (0, 9.5 + lw / 2, 6, lw),
                             (-3 + lw / 2, 11.25, lw, 3.5), (3 - lw / 2, 11.25, lw, 3.5),
                             (0, 11.5 - lw / 2, 2, lw), (0, 10.0 + lw / 2, 2, lw),
                             (-1 + lw / 2, 10.75, lw, 1.5), (1 - lw / 2, 10.75, lw, 1.5)):
        parts.append(rbox('mark', (fx, yc, zc), (0.012, wy, hz), 0, 1, white))
    # rim bracket
    parts.append(rbox('bracket', (s * 42.75, 0, 9.92), (0.48, 0.55, 0.16), 0.04, 2, mat('Rim', 'ff5a1f', 0.35, 0.5)))
    # shot clock on top of the board
    parts.append(rbox('shotclock_box', (s * 43.25, 0, 13.55), (0.5, 2.3, 0.95), 0.08, 2, mat('ShotClockBox', '111318', 0.5)))
    stanchion = join('Stanchion_' + tag, parts)

    disp = mat('ShotClockDisplay', 'ffffff', 0.4, image='shotclock.png', emit=2.0)
    d = []
    for face in (-1, 1):     # one display toward the court, one toward the baseline crowd
        bpy.ops.mesh.primitive_plane_add(size=1)
        p = bpy.context.object
        p.scale = (1.9, 0.8, 1)
        p.rotation_euler = (math.pi / 2, 0, (math.pi / 2) * (-s * face))
        p.location = (s * 43.25 + face * s * 0.252, 0, 13.55)
        apply_all(p)
        if face * s < 0:      # mirror the UVs so the digits read correctly on this side
            for l in p.data.uv_layers[0].data:
                l.uv = (1 - l.uv[0], l.uv[1])
        d.append(p)
    sc = join('ShotClockDisplay_' + tag, d)
    sc.data.materials.append(disp)

    glass = rbox('Backboard_' + tag, (s * 43.05, 0, 11.25), (0.1, 6.0, 3.5), 0.02, 2,
                 mat('Glass', 'dfeaf2', 0.05, alpha=0.28))

    bpy.ops.mesh.primitive_torus_add(major_radius=0.78, minor_radius=0.032, major_segments=96,
                                     minor_segments=16, location=(hx, 0, 9.968))
    rim = bpy.context.object; rim.name = 'Rim_' + tag
    for p in rim.data.polygons:
        p.use_smooth = True
    rim.data.materials.append(mat('Rim', 'ff5a1f', 0.35, 0.5))

    net = make_net('Net_' + tag, hx)
    return [stanchion, sc, glass, rim, net]


def make_net(name, hx, N=14, L=7):
    """Real 3D net: diamond mesh of cords hung from the rim."""
    verts, edges = [], []
    top_z, bot_z, r_top, r_bot = 9.95, 8.35, 0.75, 0.42
    for l in range(L):
        t = l / (L - 1)
        z = top_z + (bot_z - top_z) * t
        r = r_top + (r_bot - r_top) * (t ** 0.8)
        for i in range(N):
            a = 2 * math.pi * (i + 0.5 * (l % 2)) / N
            verts.append((hx + r * math.cos(a), r * math.sin(a), z))
    idx = lambda l, i: l * N + (i % N)
    for l in range(L - 1):
        for i in range(N):
            if l % 2 == 0:
                edges += [(idx(l, i), idx(l + 1, i)), (idx(l, i), idx(l + 1, i - 1))]
            else:
                edges += [(idx(l, i), idx(l + 1, i)), (idx(l, i), idx(l + 1, i + 1))]
    for i in range(N):      # loops around the rim and the bottom hem
        edges.append((idx(0, i), idx(0, i + 1)))
        edges.append((idx(L - 1, i), idx(L - 1, i + 1)))
    me = bpy.data.meshes.new(name); me.from_pydata(verts, edges, []); me.update()
    ob = link(bpy.data.objects.new(name, me))
    activate(ob)
    bpy.ops.object.convert(target='CURVE')
    ob.data.bevel_depth = 0.014
    ob.data.bevel_resolution = 2
    ob.data.use_fill_caps = True
    bpy.ops.object.convert(target='MESH')
    for p in ob.data.polygons:
        p.use_smooth = True
    ob.data.materials.append(mat('Net', 'f4f4f4', 0.8))
    return ob


# ---------------------------------------------------------------------------
def chair(color='202227'):
    m = mat('Seat_' + color, color, 0.55)
    legs = mat('ChairLegs', '8a8f99', 0.4, 0.7)
    parts = [rbox('c_seat', (0, 0, 1.45), (1.6, 1.6, 0.35), 0.12, 2, m),
             rbox('c_back', (0, 0.72, 2.2), (1.55, 0.24, 1.15), 0.12, 2, m),     # low padded back
             rbox('c_leg1', (0, -0.55, 0.65), (1.3, 0.12, 1.3), 0, 1, legs),
             rbox('c_leg2', (0, 0.55, 0.65), (1.3, 0.12, 1.3), 0, 1, legs)]
    return join('chair', parts)


def ell(name, center, radii, material, segs=14, rings=8):
    """Ellipsoid (smooth shaded)."""
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segs, ring_count=rings, radius=1, location=center)
    ob = bpy.context.object; ob.name = name
    ob.scale = radii
    apply_all(ob)
    for p in ob.data.polygons:
        p.use_smooth = True
    ob.data.materials.append(material)
    return ob


def limb(name, a, b, r0, r1, material, verts=10):
    """Tapered round limb from point a (radius r0) to point b (radius r1), capped."""
    a, b = Vector(a), Vector(b)
    d = b - a
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r0, radius2=r1, depth=d.length,
                                    location=(a + b) / 2)
    ob = bpy.context.object; ob.name = name
    ob.rotation_mode = 'QUATERNION'
    ob.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d.normalized())
    apply_all(ob)
    for p in ob.data.polygons:
        p.use_smooth = True
    ob.data.set_sharp_from_angle(angle=math.radians(50))
    ob.data.materials.append(material)
    return ob


def fan(shirt, skin, hair, extra=None):
    """Seated spectator with real proportions (about 900 triangles). Faces -Y, sits on a seat
    whose top is at 1.62 ft. extra: a cap colour material, or None."""
    pants = mat('FanPants', '2a3140', 0.8)
    shoe = mat('FanShoe', 'e6e6e6', 0.6)
    parts = []
    lean = rnd.uniform(-0.06, 0.10)                       # some sit back, some lean in
    sh = Vector((0, 0.12 - lean, 3.08))                   # shoulder centre
    parts.append(rbox('f_torso', (0, 0.12 - lean / 2, 2.35), (1.18, 0.62, 1.55), 0.26, 2, shirt))
    parts.append(limb('f_neck', sh + Vector((0, 0, -0.05)), sh + Vector((0, -0.02, 0.32)), 0.15, 0.14, skin, 8))
    hc = sh + Vector((0, -0.05, 0.68))                    # head centre
    parts.append(ell('f_head', hc, (0.29, 0.33, 0.39), skin, 14, 9))
    style = rnd.random()
    if extra is not None and style < 0.18:                # cap with a brim
        parts.append(ell('f_cap', hc + Vector((0, 0.02, 0.13)), (0.31, 0.35, 0.27), extra, 14, 7))
        parts.append(rbox('f_brim', hc + Vector((0, -0.36, 0.16)), (0.42, 0.34, 0.05), 0.04, 1, extra))
    elif style < 0.80:                                    # short hair
        parts.append(ell('f_hair', hc + Vector((0, 0.04, 0.08)), (0.305, 0.345, 0.34), hair, 14, 8))
    elif style < 0.92:                                    # long hair down the back
        parts.append(ell('f_hair', hc + Vector((0, 0.06, 0.02)), (0.32, 0.35, 0.42), hair, 14, 8))
        parts.append(rbox('f_hairback', hc + Vector((0, 0.18, -0.45)), (0.55, 0.22, 0.7), 0.1, 2, hair))
    for sx in (-1, 1):
        s0 = sh + Vector((sx * 0.58, 0, -0.08))
        el = Vector((sx * 0.66, -0.12 - lean, 2.15))
        hand = Vector((sx * 0.40, -0.95, 1.95))
        if rnd.random() < 0.06:                           # cheering: hand up
            el = s0 + Vector((sx * 0.2, -0.1, 0.9)); hand = el + Vector((0, -0.05, 0.9))
        parts.append(limb('f_uarm', s0, el, 0.16, 0.13, shirt, 8))
        parts.append(limb('f_farm', el, hand, 0.12, 0.09, skin, 8))
        parts.append(ell('f_hand', hand, (0.09, 0.12, 0.08), skin, 8, 5))
        hip, knee, ank = Vector((sx * 0.30, 0.05, 1.82)), Vector((sx * 0.32, -1.30, 1.88)), Vector((sx * 0.34, -1.42, 0.22))
        parts.append(limb('f_thigh', hip, knee, 0.24, 0.18, pants, 10))
        parts.append(limb('f_shin', knee, ank, 0.16, 0.12, pants, 10))
        parts.append(rbox('f_shoe', ank + Vector((0, -0.18, -0.12)), (0.30, 0.78, 0.24), 0.09, 2, shoe))
    return join('fan', parts)


def place(ob, loc, yaw):
    ob.location = loc
    ob.rotation_euler = (0, 0, yaw)
    apply_all(ob)
    activate(ob)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return ob


def seating():
    chairs, fans = [], []
    # a home crowd: mostly blue and gold, some white and black, a few visitors' wine
    shirts = [mat('FanShirt_%d' % i, c, 0.75) for i, c in enumerate(
        ['1d428a', 'fdc02d', '1d428a', 'fdc02d', 'f2f2f2', '222428', '6e7480', '860038', '16305e'])]
    skins = [mat('FanSkin_%d' % i, c, 0.6) for i, c in enumerate(['e6b896', 'cf9b74', 'a8714c', '7a4a30', '573421'])]
    hairs = [mat('FanHair_%d' % i, c, 0.8) for i, c in enumerate(['2a1d17', '4a3226', '9a6a3a', '161616', '8c8c8c'])]
    caps = [mat('FanCap_%d' % i, c, 0.7) for i, c in enumerate(['1d428a', 'fdc02d', '111111'])]

    def seat(x, y, yaw, color='202227', p_fan=0.8):
        chairs.append(place(chair(color), (x, y, 0), yaw))
        if rnd.random() < p_fan:
            f = fan(rnd.choice(shirts), rnd.choice(skins), rnd.choice(hairs), rnd.choice(caps))
            fans.append(place(f, (x, y, 0), yaw))

    # courtside rows along the near sideline (y < 0): face the court (+y)
    for row, y in enumerate((-28.6, -31.0, -33.4)):
        for i in range(30):
            x = -43.5 + i * 3.0
            seat(x, y - 0 * row, math.pi, p_fan=0.85)
    # far sideline: scorer's table in the middle, team benches either side, seats beyond
    for sx in (-1, 1):
        color = 'a3161f'                     # red bench chairs
        for i in range(9):
            seat(sx * (17 + i * 2.2), 30.2, 0, color, p_fan=0.0)
        for i in range(4):
            seat(sx * (39 + i * 2.6), 29.4, 0, p_fan=0.8)
    for i in range(10):
        seat(-11.25 + i * 2.5, 33.0, 0, p_fan=0.0)
    # behind the baselines (away from the stanchions)
    for sx in (-1, 1):
        for row, x in enumerate((57.0, 59.6)):
            for i in range(16):
                y = -23 + i * 3.0
                if abs(y) < 5:
                    continue
                seat(sx * x, y, -sx * math.pi / 2, p_fan=0.8)
    c = to_palette(join('CourtsideChairs', chairs), 'ChairColors', 0.55)
    f = to_palette(join('CourtsideFans', fans), 'FanColors', 0.72)
    return [c, f]


def scorers_table():
    parts = [rbox('table_top', (0, 31.2, 2.62), (28.5, 3.0, 0.22), 0.05, 2, mat('TableTop', '111318', 0.3)),
             rbox('table_body', (0, 31.4, 1.25), (28, 2.4, 2.5), 0.05, 2, mat('TableBody', '0b0d12', 0.5))]
    t = join('ScorersTable', parts)
    bpy.ops.mesh.primitive_plane_add(size=1)
    led = bpy.context.object; led.name = 'ScorersTableLED'
    led.scale = (27.6, 2.2, 1); led.rotation_euler = (math.pi / 2, 0, 0)
    led.location = (0, 30.18, 1.3)
    apply_all(led)
    # tile the ad strip 3 times along the table
    for l in led.data.uv_layers[0].data:
        l.uv = (l.uv[0] * 3.0, l.uv[1])
    led.data.materials.append(mat('LED', 'ffffff', 0.5, image='ads.jpg', emit=1.25))
    return [t, led]


# ---------------------------------------------------------------------------
def rr_point(a, b, r, t):
    """Point and outward normal on a rounded rectangle (half sizes a, b, corner radius r),
    t in [0,1) around the perimeter, counter-clockwise from +x."""
    sa, sb = a - r, b - r
    segs = [2 * sb, math.pi * r / 2, 2 * sa, math.pi * r / 2, 2 * sb, math.pi * r / 2, 2 * sa, math.pi * r / 2]
    L = sum(segs)
    d = (t % 1.0) * L
    centers = [(sa, sb), (-sa, sb), (-sa, -sb), (sa, -sb)]
    for k, sl in enumerate(segs):
        if d <= sl or k == 7:
            u = d / sl if sl > 0 else 0
            side = k // 2
            if k % 2 == 0:      # straight edge
                if side == 0: p, n = (a, -sb + 2 * sb * u), (1, 0)
                elif side == 1: p, n = (sa - 2 * sa * u, b), (0, 1)
                elif side == 2: p, n = (-a, sb - 2 * sb * u), (-1, 0)
                else: p, n = (-sa + 2 * sa * u, -b), (0, -1)
            else:
                cx, cy = centers[side]
                ang = math.pi / 2 * side + math.pi / 2 * u
                n = (math.cos(ang), math.sin(ang))
                p = (cx + r * n[0], cy + r * n[1])
            return Vector((p[0], p[1])), Vector(n), L
        d -= sl


def stands():
    crowd = mat('Crowd', 'ffffff', 0.9, image='crowd.jpg')
    wall = mat('StandsWall', '0d1018', 0.8)
    N = 220
    out = []

    def bowl(name, a0, b0, r0, rows, depth, rise, z0, row0=0):
        verts, faces, uvs = [], [], {}
        rings = []
        for k in range(rows + 1):
            d = k * depth
            ring = []
            for i in range(N):
                p, n, L = rr_point(a0 + d, b0 + d, r0 + d, i / N)
                ring.append((p.x, p.y, z0 + k * rise))
            rings.append(ring)
        for ring in rings:
            verts += ring
        _, _, L0 = rr_point(a0, b0, r0, 0)
        me_faces = []
        for k in range(rows):
            vr = ((row0 + k) % 16) / 16.0
            for i in range(N):
                i2 = (i + 1) % N
                f = (k * N + i, k * N + i2, (k + 1) * N + i2, (k + 1) * N + i)
                me_faces.append(f)
                u0, u1 = i / N * L0 / 140.0, (i + 1) / N * L0 / 140.0
                fi = len(me_faces) - 1
                uvs[(fi, f[0])] = (u0, 1 - vr - 1 / 16)
                uvs[(fi, f[1])] = (u1, 1 - vr - 1 / 16)
                uvs[(fi, f[2])] = (u1, 1 - vr)
                uvs[(fi, f[3])] = (u0, 1 - vr)
        ob = mesh_from(name, verts, me_faces, uvs, crowd)
        return ob, rings

    # front wall around the floor level
    wall_obs = []
    lower, rings_l = bowl('StandsLower', 68, 44, 16, 16, 2.9, 1.35, 3.0)
    upper, rings_u = bowl('StandsUpper', 68 + 16 * 2.9 + 6, 44 + 16 * 2.9 + 6, 16 + 16 * 2.9 + 6, 16, 2.9, 1.9, 34.0, 5)
    out += [lower, upper]

    def band(name, ring_src_a, ring_src_b, material, uv_scale=None):
        verts = ring_src_a + ring_src_b
        faces = [(i, (i + 1) % N, N + (i + 1) % N, N + i) for i in range(N)]
        uvs = None
        if uv_scale:
            uvs = {}
            for fi, f in enumerate(faces):
                i = f[0]
                u0, u1 = -i / N * uv_scale, -(i + 1) / N * uv_scale   # reads left-to-right from inside
                uvs[(fi, f[0])] = (u0, 0); uvs[(fi, f[1])] = (u1, 0)
                uvs[(fi, f[2])] = (u1, 1); uvs[(fi, f[3])] = (u0, 1)
        return mesh_from(name, verts, faces, uvs, material)

    base = [(x, y, 0.0) for (x, y, z) in rings_l[0]]
    # the wall in front of the first row is a lit LED board, as courtside signage on TV
    out.append(band('CourtsideLED', base, rings_l[0], mat('LED', 'ffffff', 0.5, image='ads.jpg', emit=1.25), uv_scale=9))
    # LED ribbon fascia between the decks
    top_l = rings_l[-1]
    ribbon_bot = [(x, y, z + 0.0) for (x, y, z) in top_l]
    ribbon_top = []
    for i in range(N):
        p, n, L = rr_point(68 + 16 * 2.9, 44 + 16 * 2.9, 16 + 16 * 2.9, i / N)
        ribbon_top.append((p.x, p.y, 30.0))
    out.append(band('LEDRibbon', ribbon_bot, ribbon_top, mat('LED', 'ffffff', 0.5, image='ads.jpg', emit=1.25), uv_scale=14))
    # connect the ribbon top to the upper deck front
    out.append(band('DeckFascia', ribbon_top, [(x, y, 34.0) for (x, y, z) in rings_u[0]], wall))
    # back wall up to the roof
    top_u = rings_u[-1]
    out.append(band('BackWall', top_u, [(x, y, 110.0) for (x, y, z) in top_u], wall))
    return out


def roof_and_board():
    out = []
    dark = mat('Roof', '07090d', 0.9)
    out.append(rbox('Roof', (0, 0, 112), (300, 240, 2), material=dark))
    # center-hung video board
    frame = mat('BoardFrame', '15171d', 0.4, 0.5)
    out.append(rbox('ScoreboardFrame', (0, 0, 58), (27, 21, 16.5), 0.6, 2, frame))
    out.append(rbox('ScoreboardRingTop', (0, 0, 67.2), (24, 18, 1.6), 0.4, 2, mat('LED', 'ffffff', 0.5, image='ads.jpg', emit=1.25)))
    out.append(rbox('ScoreboardRingBot', (0, 0, 48.8), (22, 16, 1.6), 0.4, 2, mat('LED', 'ffffff', 0.5, image='ads.jpg', emit=1.25)))
    scr = mat('Screen', 'ffffff', 0.4, image='screen.jpg', emit=1.4)
    planes = []
    for (loc, rot, sc) in (((0, -10.56, 58), (math.pi / 2, 0, 0), (25, 14.5, 1)),
                           ((0, 10.56, 58), (math.pi / 2, 0, math.pi), (25, 14.5, 1)),
                           ((13.56, 0, 58), (math.pi / 2, 0, math.pi / 2), (19, 14.5, 1)),
                           ((-13.56, 0, 58), (math.pi / 2, 0, -math.pi / 2), (19, 14.5, 1))):
        bpy.ops.mesh.primitive_plane_add(size=1)
        p = bpy.context.object; p.scale = sc; p.rotation_euler = rot; p.location = loc
        apply_all(p); planes.append(p)
    s = join('ScoreboardScreens', planes); s.data.materials.append(scr)
    out.append(s)
    # catwalk light banks
    lamp = mat('ArenaLights', 'fff6e0', 0.3, emit=6.0)
    lights = []
    for ix in range(-3, 4):
        for iy in (-1, 1):
            lights.append(rbox('lamp', (ix * 14, iy * 28, 96), (8, 2.2, 0.8), 0.2, 2, lamp))
    for sx in (-1, 1):
        for iy in range(-2, 3):
            lights.append(rbox('lamp', (sx * 60, iy * 12, 96), (2.2, 8, 0.8), 0.2, 2, lamp))
    out.append(join('ArenaLights', lights))
    return out


def basketball():
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.39, segments=64, ring_count=32, location=(0, 0, 0.39))
    b = bpy.context.object; b.name = 'Basketball'
    for p in b.data.polygons:
        p.use_smooth = True
    b.data.materials.append(mat('Basketball', 'ffffff', 0.7, image='basketball.jpg'))
    return b


# ---------------------------------------------------------------------------
def preview(d):
    os.makedirs(d, exist_ok=True)
    sc = bpy.context.scene
    rtools.studio(floor=False, world=(0.05, 0.05, 0.07))
    bpy.data.objects['PreviewKey'].data.energy = 3.0
    for name, loc, tgt, lens in (('broadcast', (0, -78, 34), (0, 0, 2), 28),
                                 ('baseline', (-66, 0, 18), (10, 0, 4), 28),
                                 ('hoop', (-30, -14, 11), (-41.75, 0, 9.5), 35),
                                 ('wide', (55, -95, 60), (0, 0, 5), 24)):
        rtools.camera(loc, tgt, lens=lens)
        rtools.render(os.path.join(d, f'court_{name}.png'), 1280, 720)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not all(os.path.exists(os.path.join(TEX, f)) for f in ('floor.jpg', 'apron.jpg')):
        import subprocess
        subprocess.check_call(['python3', os.path.join(HERE, 'make_textures.py'), 'court', TEX])
    floor()
    hoop(1); hoop(-1)
    seating()
    scorers_table()
    stands()
    roof_and_board()
    basketball()
    total = 0
    for ob in bpy.data.objects:
        if ob.type == 'MESH':
            ob.data.name = ob.name
            total += sum(len(p.vertices) - 2 for p in ob.data.polygons)
            print(f'{ob.name:22s} {len(ob.data.polygons):7d} faces')
    print('total triangles', total)
    os.makedirs(os.path.join(ROOT, 'site', 'assets'), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, 'court.blend'))
    if PREVIEW:
        preview(PREVIEW)
        for o in list(bpy.data.objects):
            if o.name.startswith('Preview'):
                bpy.data.objects.remove(o)
    out = os.path.join(ROOT, 'site', 'assets', 'court.glb')
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', use_selection=True,
                              export_image_format='AUTO', export_jpeg_quality=88,   # PNG stays PNG (the crowd palettes must not blur)
                              export_yup=True, export_apply=True, export_animations=False,
                              export_lights=False, export_cameras=False)
    print('exported', out, os.path.getsize(out) // 1024, 'KB')


main()
