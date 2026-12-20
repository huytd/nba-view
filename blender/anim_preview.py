"""Animation checks for the player rig (runs inside Blender after the clips are baked).

contact_sheets(): renders N frames of every clip to DIR/clip_<name>_<i>.png
checks(): numeric checks per clip, written to DIR/anim_checks.json
  - ground: lowest skinned vertex per frame (feet should touch z=0 when grounded, never sink)
  - slide: for locomotion, how far a planted toe drifts from the expected ground speed
  - hand_ball: distance from the ball center to the nearest palm while the ball is held
  - feet_gap: closest distance between the two ankles (feet must not cross)
"""
import bpy
import sdf_body as B, os, json, math
import numpy as np
from mathutils import Vector
import rtools


def _mesh_minz(body):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    me = ev.to_mesh()
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', co)
    ev.to_mesh_clear()
    co = co.reshape(-1, 3) @ np.array(body.matrix_world.to_3x3()).T + np.array(body.matrix_world.translation)
    return float(co[:, 2].min()), co


def checks(rig, meta, d):
    body = [c for c in rig.children if c.type == 'MESH'][0]
    sc = bpy.context.scene
    out = {}
    for name, info in meta['clips'].items():
        act = bpy.data.actions[name]
        rig.animation_data.action = act
        n = int(act.frame_end)
        r = {'frames': n + 1, 'ground_min': [], 'feet_gap_min': 9.0, 'hand_ball_err_max': 0.0}
        toes = {'L': [], 'R': []}
        for f in range(0, n + 1):
            sc.frame_set(f)
            minz, _ = _mesh_minz(body)
            r['ground_min'].append(round(minz, 3))
            pb = rig.pose.bones
            aL = rig.matrix_world @ pb['foot_L'].head; aR = rig.matrix_world @ pb['foot_R'].head
            r['feet_gap_min'] = min(r['feet_gap_min'], (aL - aR).length)
            for s in 'LR':
                toes[s].append(tuple(rig.matrix_world @ pb['toe_' + s].head))
            ball = pb['ball']
            if ball.scale[0] > 0.5 and not info.get('ball_free'):
                bc = rig.matrix_world @ ball.head
                best = 9
                for s in 'LR':
                    h = pb['hand_' + s]
                    palm = rig.matrix_world @ (h.head + (h.tail - h.head) * (B.PALM_OFF / B.L_PALM))
                    best = min(best, (palm - bc).length)
                r['hand_ball_err_max'] = max(r['hand_ball_err_max'], abs(best - (meta['ballRadius'] + B.PALM_HALF)))
        g = np.array(r['ground_min'])
        r['ground_min_lowest'] = float(g.min())
        r['ground_frames_touching'] = int((g < 0.03).sum())
        if info.get('speed'):
            # planted toe (ball of foot on the floor): its velocity should be -speed along travel
            v = info['speed']
            dirv = np.array(info['dir'])                    # three.js axes
            dir_b = np.array([dirv[0], -dirv[2], 0.0])       # back to Blender axes
            err = []
            for s in 'LR':
                T = np.array(toes[s])
                for i in range(len(T) - 1):
                    if T[i, 2] < 0.115 and T[i + 1, 2] < 0.115:
                        vel = (T[i + 1] - T[i]) * meta['fps']
                        err.append(np.linalg.norm(vel[:2] + dir_b[:2] * v))
            r['slide_ft_s_max'] = round(float(max(err)), 3) if err else None
            r['slide_samples'] = len(err)
        r['feet_gap_min'] = round(r['feet_gap_min'], 3)
        r['hand_ball_err_max'] = round(r['hand_ball_err_max'], 3)
        del r['ground_min']
        out[name] = r
        print('check', name, r)
    with open(os.path.join(d, 'anim_checks.json'), 'w') as f:
        json.dump(out, f, indent=1)
    return out


def contact_sheets(rig, meta, d, per_clip=6, size=(260, 360)):
    os.makedirs(d, exist_ok=True)
    checks(rig, meta, d)
    rtools.studio()
    sc = bpy.context.scene
    sc.eevee.taa_render_samples = 8
    # a ball to visualize the ball bone
    if 'PreviewBall' not in bpy.data.objects:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.39, segments=32, ring_count=16)
        b = bpy.context.object; b.name = 'PreviewBall'
        m = bpy.data.materials.new('PreviewBallMat'); m.use_nodes = True
        m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.8, 0.25, 0.05, 1)
        b.data.materials.append(m)
        c = b.constraints.new('CHILD_OF'); c.target = rig; c.subtarget = 'ball'
        c.inverse_matrix.identity()
        bpy.ops.object.shade_smooth()
    ball = bpy.data.objects['PreviewBall']
    views = (('a', (4.6, -9.8, 4.4), (0, -0.4, 3.6)), ('b', (10.5, -0.6, 3.9), (0, -0.4, 3.6)))
    for name, info in meta['clips'].items():
        act = bpy.data.actions[name]
        rig.animation_data.action = act
        n = int(act.frame_end)
        for i in range(per_clip):
            f = round(i * n / (per_clip - 1 if not info['loop'] else per_clip))
            sc.frame_set(f)
            ball.hide_render = rig.pose.bones['ball'].scale[0] < 0.5
            for vn, loc, tgt in views:
                rtools.camera(loc, tgt, lens=40)
                rtools.render(os.path.join(d, f'clip_{name}_{vn}{i}.png'), *size)
    print('contact sheets done')


def rig_test(rig, d):
    pass
