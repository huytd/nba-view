"""Build the rigged, animated basketball player in Blender and export it as glTF.

    blender -b --factory-startup -P blender/build_player.py -- [--stage mesh|rig|all] [--preview DIR]

Inputs: build/body_tv.npz (from make_body_mesh.py).
Outputs: blender/player.blend, site/assets/player.glb, site/assets/player.json
"""
import bpy, bmesh, sys, os, math, json
import numpy as np
from mathutils import Vector, Matrix, Quaternion

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import sdf_body as B
import rtools

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
STAGE = argv[argv.index('--stage') + 1] if '--stage' in argv else 'all'
PREVIEW = argv[argv.index('--preview') + 1] if '--preview' in argv else None
# decimation budget per piece (triangles); about 60k drawn per player (one hair style shown)
TRIS = {'Body': 26000, 'Hands': 6000, 'Eyes': 500, 'Iris': 300, 'Brows': 300, 'Hair': 2500, 'HairTall': 3000,
        'Beard': 2000, 'Jersey': 6000, 'JerseyTrim': 3000, 'Shorts': 6000, 'ShortsTrim': 3000, 'Socks': 1500,
        'Shoes': 5000, 'Soles': 3500, 'Laces': 1000}

MATS = {  # name: (base color sRGB hex, roughness). Recolored per team / player in the page.
    'Skin': ('f1c3a2', 0.62),
    'Hair': ('2a1d17', 0.8),
    'HairTall': ('2a1d17', 0.85),
    'Beard': ('2a1d17', 0.85),
    'Brows': ('1e1611', 0.85),
    'Eye': ('cdc3b8', 0.25),
    'Iris': ('2a1a12', 0.12),
    'Jersey': ('ffffff', 0.68),     # color comes from the jersey texture
    'Trim': ('3d8fe6', 0.6),
    'Shorts': ('ff7f32', 0.68),
    'Socks': ('ff7f32', 0.85),
    'Shoes': ('49a8f2', 0.5),
    'Sole': ('f6f6f6', 0.55),
    'Laces': ('ffffff', 0.7),
}


def srgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c] + [1]


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = 30
    bpy.context.scene.unit_settings.system = 'NONE'


# ---------------------------------------------------------------------------
# mesh
# ---------------------------------------------------------------------------
def import_piece(data, name):
    v, f = data[name + '_v'], data[name + '_f']
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v)); me.vertices.foreach_set('co', v.ravel())
    me.loops.add(f.size); me.loops.foreach_set('vertex_index', f.ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set('loop_start', np.arange(0, f.size, 3))
    me.update(); me.validate()
    vol = sum(p.center.dot(p.normal) * p.area for p in me.polygons)
    if vol < 0:
        me.flip_normals()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def make_material(name, hexc, rough, image=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = srgb(hexc)
    bsdf.inputs['Roughness'].default_value = rough
    bsdf.inputs['Specular IOR Level'].default_value = 0.3
    if image is not None:
        tex = m.node_tree.nodes.new('ShaderNodeTexImage'); tex.image = image
        if name == 'Jersey':
            m.node_tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
        else:   # detail map multiplied with the material color
            mix = m.node_tree.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'
            mix.inputs['Factor'].default_value = 1.0
            mix.inputs[6].default_value = srgb(hexc)
            m.node_tree.links.new(tex.outputs['Color'], mix.inputs[7])
            m.node_tree.links.new(mix.outputs[2], bsdf.inputs['Base Color'])
    return m


def texture_image(kind, name):
    path = os.path.join(ROOT, 'build', name + '.png')
    if not os.path.exists(path):
        import subprocess
        subprocess.check_call(['python3', os.path.join(HERE, 'make_textures.py'), kind, path])
    img = bpy.data.images.load(path)
    img.name = name
    return img


def activate(ob):
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)


def decimate(ob, tris):
    n = len(ob.data.polygons)
    if n > tris:
        activate(ob)
        m = ob.modifiers.new('dec', 'DECIMATE'); m.ratio = tris / n
        bpy.ops.object.modifier_apply(modifier='dec')
    # collapsing edges can push a vertex past the surface; nothing may poke through the floor
    for v in ob.data.vertices:
        if v.co.z < 0.0:
            v.co.z = 0.0
    for p in ob.data.polygons:
        p.use_smooth = True


# planar UV projections: the face (front of the head) and the jersey (front / back halves)
FACE_X, FACE_Z0, FACE_Z1 = 0.32, 5.66, 6.62
JERSEY_W, JERSEY_Z0, JERSEY_Z1 = 0.72, 3.55, 5.75


def uv_pieces(ob, kind):
    me = ob.data
    uv = me.uv_layers.new(name='UVMap')
    for p in me.polygons:
        front = p.normal.y < 0
        face = kind == 'Body' and p.center.z > FACE_Z0 + 0.02 and p.normal.y < -0.3 and abs(p.center.x) < FACE_X
        for li in p.loop_indices:
            x, y, z = me.vertices[me.loops[li].vertex_index].co
            if kind == 'Jersey':
                u = 0.25 + 0.25 * x / JERSEY_W if front else 0.75 - 0.25 * x / JERSEY_W
                v = (z - JERSEY_Z0) / (JERSEY_Z1 - JERSEY_Z0)
            elif face:
                u = 0.75 + 0.25 * x / FACE_X
                v = 0.5 + 0.5 * (z - FACE_Z0) / (FACE_Z1 - FACE_Z0)
            else:
                u = v = 0.06
            uv.data[li].uv = (min(max(u, 0.001), 0.999), min(max(v, 0.001), 0.999))


def build_body():
    data = np.load(os.path.join(ROOT, 'build', 'body_tv.npz'))
    imgs = {'Jersey': texture_image('jersey', 'jersey'), 'Skin': texture_image('skin', 'skin')}
    mats = {n: make_material(n, *MATS[n], image=imgs.get(n)) for n in MATS}
    obs = {}
    for name, (fn, mat, *_r) in B.PIECES.items():
        ob = import_piece(data, name)
        decimate(ob, TRIS[name])
        ob.data.materials.append(mats[mat])
        uv_pieces(ob, name)
        obs[name] = ob
        print(f'{name:11s} {len(ob.data.polygons)} tris')
    return obs


# ---------------------------------------------------------------------------
# armature
# ---------------------------------------------------------------------------
# (name, head, tail, parent, rest pole for roll or None, deform)
def bone_specs():
    j = {k: Vector(v) for k, v in B.J.items()}
    sp = [
        ('root', Vector((0, 0, 0)), Vector((0, -0.8, 0)), None, None, False),
        ('hips', j['hips'], j['spine'], 'root', None, True),
        ('spine', j['spine'], j['spine1'], 'hips', None, True),
        ('spine1', j['spine1'], j['spine2'], 'spine', None, True),
        ('spine2', j['spine2'], j['chest_top'], 'spine1', None, True),
        ('neck', j['neck'], j['head'], 'spine2', None, True),
        ('head', j['head'], j['head_top'], 'neck', None, True),
        ('ball', Vector((0, -1.2, 3.2)), Vector((0, -1.2, 3.6)), 'root', None, False),
    ]
    back, fwd = Vector((0, 1, 0)), Vector((0, -1, 0))
    for s in 'LR':
        sp += [
            ('clavicle_' + s, j['clav_' + s], j['shoulder_' + s], 'spine2', None, True),
            ('upperarm_' + s, j['shoulder_' + s], j['elbow_' + s], 'clavicle_' + s, back, True),
            ('forearm_' + s, j['elbow_' + s], j['fmid_' + s], 'upperarm_' + s, back, True),
            ('forearm_twist_' + s, j['fmid_' + s], j['wrist_' + s], 'forearm_' + s, back, True),
            ('hand_' + s, j['wrist_' + s], j['knuckle_' + s], 'forearm_twist_' + s, back, True),
            ('fingers_' + s, j['knuckle_' + s], j['fingertip_' + s], 'hand_' + s, back, True),
            ('thumb_' + s, j['thumb0_' + s], j['thumb1_' + s], 'hand_' + s, back, True),
            ('thigh_' + s, j['hip_' + s], j['knee_' + s], 'hips', fwd, True),
            ('shin_' + s, j['knee_' + s], j['ankle_' + s], 'thigh_' + s, fwd, True),
            ('foot_' + s, j['ankle_' + s], j['ball_' + s], 'shin_' + s, None, True),
            ('toe_' + s, j['ball_' + s], j['toe_' + s], 'foot_' + s, None, True),
        ]
    return sp


def build_armature():
    arm = bpy.data.armatures.new('Rig')
    ob = bpy.data.objects.new('Rig', arm)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for name, h, t, par, pole, deform in bone_specs():
        eb = arm.edit_bones.new(name)
        eb.head, eb.tail = h, t
        eb.use_deform = deform
        d = (t - h).normalized()
        if pole is not None:
            x = pole.cross(d).normalized()
        else:
            x = Vector((1, 0, 0)) - d * d.x
            if x.length < 1e-3:
                x = Vector((0, 0, 1)) - d * d.z
            x.normalize()
        eb.align_roll(x.cross(d))
        if par:
            eb.parent = arm.edit_bones[par]
            eb.use_connect = (eb.parent.tail - eb.head).length < 1e-4
    bpy.ops.object.mode_set(mode='OBJECT')
    for pb in ob.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    return ob


def smoothstep(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def trunk_weights(body, rig):  # body: any mesh with the rig's vertex groups
    """Bone heat gives the spine chain almost nothing on this boxy torso (hips and clavicles
    win), so spine bends shear the chest. Redistribute each torso vertex's trunk weight
    along the chain by height, with the clavicles taking over only near the shoulders."""
    chain = ['hips', 'spine', 'spine1', 'spine2', 'neck']
    bones = rig.data.bones
    ctr = [(bones[b].head_local.z + bones[b].tail_local.z) / 2 for b in chain]
    trunk = chain + ['clavicle_L', 'clavicle_R']
    gi = {n: body.vertex_groups[n].index for n in trunk}
    grp = {i: body.vertex_groups[i] for i in gi.values()}
    for v in body.data.vertices:
        x, z = v.co.x, v.co.z
        if abs(x) > 0.95 or z < 3.30 or z > 5.95:
            continue
        S = sum(g.weight for g in v.groups if g.group in grp)
        if S < 1e-4:
            continue
        w = [0.0] * len(chain)
        if z <= ctr[0]:
            w[0] = 1.0
        elif z >= ctr[-1]:
            w[-1] = 1.0
        else:
            for k in range(len(chain) - 1):
                if ctr[k] <= z <= ctr[k + 1]:
                    t = smoothstep(ctr[k], ctr[k + 1], z)
                    w[k], w[k + 1] = 1 - t, t
        # the neck only owns the centre; at the sides the shoulders (clavicles) take over
        c = smoothstep(0.30, 0.66, abs(x)) * smoothstep(4.85, 5.30, z)
        side = 'clavicle_L' if x > 0 else 'clavicle_R'
        new = {n: S * wi * (1 - c) for n, wi in zip(chain, w)}
        new[side] = S * c
        for n in trunk:
            body.vertex_groups[n].remove([v.index])
        for n, wv in new.items():
            if wv > 1e-4:
                body.vertex_groups[n].add([v.index], wv, 'REPLACE')


def trunk_only(ob, to, bones):
    """Fold weights of `bones` into `to`. The jersey hem hangs over the hips; with thigh
    weights it is lifted by hip flexion and folds through itself in crouched poses."""
    dst = ob.vertex_groups[to]
    src = [ob.vertex_groups[b] for b in bones if b in ob.vertex_groups]
    ids = {g.index for g in src}
    for v in ob.data.vertices:
        w = sum(g.weight for g in v.groups if g.group in ids)
        if w > 0:
            for g in src:
                g.remove([v.index])
            dst.add([v.index], w, 'ADD')


def waist_to_hips(ob, lo=2.85, hi=3.55):
    """Shorts: legs follow the thighs, the waist and crotch follow the pelvis. Blending by
    height stops the front from folding over itself when a knee comes up (sprint, layup)."""
    hips = ob.vertex_groups['hips']
    th = [ob.vertex_groups[b] for b in ('thigh_L', 'thigh_R')]
    ids = {g.index: g for g in th}
    for v in ob.data.vertices:
        f = smoothstep(lo, hi, v.co.z)
        f = max(f, smoothstep(0.24, 0.0, abs(v.co.x)) * smoothstep(2.55, 3.05, v.co.z))  # crotch
        if f <= 0:
            continue
        moved = 0.0
        for g in list(v.groups):
            if g.group in ids:
                w = g.weight
                ids[g.group].add([v.index], w * (1 - f), 'REPLACE')
                moved += w * f
        if moved > 0:
            hips.add([v.index], moved, 'ADD')


def remove_hidden_skin(body, cloths, keep_margin=0.14, reach=0.30):
    """Delete torso/hip/thigh skin that sits under the jersey or shorts.

    Under clothing the skin is never meant to be seen, but when the spine bends the body
    surface can push out through the cloth. Games strip that skin; we do the same: a body
    vertex is hidden if a ray along its normal hits a garment within `reach` ft, and only
    for vertices driven mostly by trunk/thigh bones (arms hang close to the jersey).
    Skin within `keep_margin` of any visible skin is kept so hems and armholes have no gaps.
    """
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree
    dg = bpy.context.evaluated_depsgraph_get()
    trees = [BVHTree.FromObject(ob, dg) for ob in cloths]
    trunk = {g.index for g in body.vertex_groups
             if g.name in ('hips', 'spine', 'spine1', 'spine2', 'clavicle_L', 'clavicle_R',
                         'thigh_L', 'thigh_R')}
    me = body.data
    hidden = np.zeros(len(me.vertices), bool)
    for v in me.vertices:
        if not v.groups:
            continue
        if max(v.groups, key=lambda g: g.weight).group not in trunk:
            continue
        n = v.normal
        o = v.co + n * 0.002
        for t in trees:
            hit = t.ray_cast(o, n, reach)
            if hit[0] is not None:
                hidden[v.index] = True
                break
    vis = KDTree(int((~hidden).sum()))
    for i in np.nonzero(~hidden)[0]:
        vis.insert(me.vertices[int(i)].co, int(i))
    vis.balance()
    for i in np.nonzero(hidden)[0]:
        if vis.find(me.vertices[int(i)].co)[2] < keep_margin:
            hidden[i] = False
    bm = bmesh.new(); bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    faces = [f for f in bm.faces if all(hidden[v.index] for v in f.verts)]
    bmesh.ops.delete(bm, geom=faces, context='FACES_ONLY')
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context='VERTS')
    bm.to_mesh(me); bm.free(); me.update()
    print(f'hidden skin removed: {len(faces)} faces')


def bind(obs, rig):
    body = obs['Body']
    # hands join the body before bone-heat weighting so the finger bones get weights
    bpy.ops.object.select_all(action='DESELECT')
    obs['Hands'].select_set(True); body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    del obs['Hands']
    bpy.ops.object.select_all(action='DESELECT')
    body.select_set(True); rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    trunk_weights(body, rig)
    empty = [v.index for v in body.data.vertices if len(v.groups) == 0]
    print('body unweighted verts:', len(empty))
    deform = [b.name for b in rig.data.bones if b.use_deform]
    for name, ob in obs.items():
        if name == 'Body':
            continue
        for bn in deform:
            ob.vertex_groups.new(name=bn)
        if name in B.HEAD_PIECES:
            ob.vertex_groups['head'].add(range(len(ob.data.vertices)), 1.0, 'REPLACE')
        elif name in ('Shoes', 'Soles', 'Laces'):
            # the shoe is rigid on the foot: toe box on the toe bone, the rest on the foot,
            # the collar a little on the shin (nothing of the body is inside it to copy from)
            by = B.J['ball_L'][1]
            for v in ob.data.vertices:
                sd = 'L' if v.co.x > 0 else 'R'
                wt = smoothstep(by + 0.10, by - 0.12, v.co.y)
                ws = 0.5 * smoothstep(0.45, 0.66, v.co.z)
                wf = max(0.0, 1.0 - wt - ws)
                for bn, w in (('toe_' + sd, wt), ('shin_' + sd, ws), ('foot_' + sd, wf)):
                    if w > 1e-4:
                        ob.vertex_groups[bn].add([v.index], w, 'REPLACE')
        else:
            activate(ob)
            dt = ob.modifiers.new('dt', 'DATA_TRANSFER'); dt.object = body
            dt.use_vert_data = True; dt.data_types_verts = {'VGROUP_WEIGHTS'}
            dt.vert_mapping = 'POLYINTERP_NEAREST'
            dt.layers_vgroup_select_src = 'ALL'; dt.layers_vgroup_select_dst = 'NAME'
            bpy.ops.object.modifier_apply(modifier='dt')
            if name in ('Jersey', 'JerseyTrim'):
                trunk_only(ob, 'hips', ('thigh_L', 'thigh_R', 'shin_L', 'shin_R'))
                # nothing of the body lies under the shirt, so the transferred weights come
                # from far-away hips and shoulders; give the shirt the spine profile directly
                trunk_weights(ob, rig)
            if name in ('Shorts', 'ShortsTrim'):
                waist_to_hips(ob)
    remove_hidden_skin(body, [obs[n] for n in ('Jersey', 'Shorts') if n in obs])
    # join into one skinned mesh
    bpy.ops.object.select_all(action='DESELECT')
    for ob in obs.values():
        ob.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    body.name = body.data.name = 'Player'
    for m in list(body.modifiers):
        body.modifiers.remove(m)
    body.parent = rig
    body.matrix_parent_inverse.identity()
    am = body.modifiers.new('Armature', 'ARMATURE'); am.object = rig
    activate(body)
    bpy.ops.object.mode_set(mode='WEIGHT_PAINT')
    bpy.ops.object.vertex_group_clean(group_select_mode='ALL', limit=0.01)
    bpy.ops.object.vertex_group_limit_total(group_select_mode='ALL', limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode='ALL', lock_active=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    print('Player', len(body.data.polygons), 'tris,', len(body.data.vertices), 'verts')
    return body


def preview_mesh(body, d):
    os.makedirs(d, exist_ok=True)
    rtools.studio()
    for name, loc in (('front', (3.0, -15, 4.2)), ('back', (-3.5, 14, 4.4)), ('side', (15, -1.5, 4.0))):
        rtools.camera(loc, (0, 0, 3.4), lens=45)
        rtools.render(os.path.join(d, f'mesh_{name}.png'), 600, 800)
    rtools.camera((1.2, -3.2, 6.25), (0, 0, 6.12), lens=60)
    rtools.render(os.path.join(d, 'mesh_head.png'), 500, 500)
    rtools.camera((3.2, -0.2, 6.2), (0, 0, 6.12), lens=60)
    rtools.render(os.path.join(d, 'mesh_head_side.png'), 500, 500)
    rtools.camera((2.9, -1.8, 3.8), (2.35, 0, 3.55), lens=50)
    rtools.render(os.path.join(d, 'mesh_hand.png'), 500, 500)
    rtools.camera((1.6, -3.6, 1.6), (0.15, -0.2, 0.4), lens=45)
    rtools.render(os.path.join(d, 'mesh_feet.png'), 500, 500)
    return
    rtools.render(os.path.join(d, 'mesh_feet.png'), 500, 500)


def main():
    reset()
    obs = build_body()
    if PREVIEW and STAGE == 'mesh':
        preview_mesh(None, PREVIEW)
        return
    rig = build_armature()
    body = bind(obs, rig)
    if STAGE == 'rig':
        if PREVIEW:
            import anim_preview
            anim_preview.rig_test(rig, PREVIEW)
        return
    import anim_clips
    meta = anim_clips.build_all(rig)
    if PREVIEW:
        import anim_preview
        if os.environ.get('CHECKS_ONLY'):
            anim_preview.checks(rig, meta, PREVIEW)
        else:
            anim_preview.contact_sheets(rig, meta, PREVIEW)
    export(rig, body, meta)


def export(rig, body, meta):
    os.makedirs(os.path.join(ROOT, 'site', 'assets'), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, 'player.blend'))
    for o in list(bpy.data.objects):
        if o.name.startswith('Preview'):
            bpy.data.objects.remove(o)
    rig.animation_data.action = None
    for pb in rig.pose.bones:
        pb.location = (0, 0, 0); pb.rotation_quaternion = (1, 0, 0, 0); pb.scale = (1, 1, 1)
    bpy.ops.object.select_all(action='DESELECT')
    rig.select_set(True); body.select_set(True)
    out = os.path.join(ROOT, 'site', 'assets', 'player.glb')
    bpy.ops.export_scene.gltf(
        filepath=out, export_format='GLB', use_selection=True,
        export_animations=True, export_animation_mode='ACTIONS', export_force_sampling=True,
        export_frame_range=False, export_anim_single_armature=True,
        export_optimize_animation_size=False, export_def_bones=False,
        export_skins=True, export_all_influences=False, export_morph=False,
        export_image_format='JPEG', export_jpeg_quality=88, export_yup=True,
        export_reset_pose_bones=True, export_apply=False)
    with open(os.path.join(ROOT, 'site', 'assets', 'player.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    print('exported', out, os.path.getsize(out) // 1024, 'KB')


main()
