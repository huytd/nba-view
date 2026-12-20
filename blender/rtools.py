"""Small helpers for headless preview renders (EEVEE)."""
import bpy, math
from mathutils import Vector


def studio(floor=True, world=(0.32, 0.34, 0.38)):
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_EEVEE_NEXT'
    sc.eevee.taa_render_samples = 16
    sc.view_settings.view_transform = 'AgX'
    w = bpy.data.worlds.get('PreviewWorld') or bpy.data.worlds.new('PreviewWorld')
    w.use_nodes = True
    w.node_tree.nodes['Background'].inputs[0].default_value = (*world, 1)
    w.node_tree.nodes['Background'].inputs[1].default_value = 1.0
    sc.world = w
    if 'PreviewKey' not in bpy.data.objects:
        ld = bpy.data.lights.new('PreviewKey', 'SUN'); ld.energy = 3.5; ld.angle = 0.2
        lo = bpy.data.objects.new('PreviewKey', ld); sc.collection.objects.link(lo)
        lo.rotation_euler = (math.radians(50), 0, math.radians(-35))
    if floor and 'PreviewFloor' not in bpy.data.objects:
        bpy.ops.mesh.primitive_plane_add(size=60)
        f = bpy.context.object; f.name = 'PreviewFloor'
        m = bpy.data.materials.new('PreviewFloorMat'); m.use_nodes = True
        m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.55, 0.42, 0.28, 1)
        f.data.materials.append(m)


def camera(loc, target, lens=50, name='PreviewCam'):
    sc = bpy.context.scene
    cam = bpy.data.objects.get(name)
    if not cam:
        cam = bpy.data.objects.new(name, bpy.data.cameras.new(name)); sc.collection.objects.link(cam)
    cam.data.lens = lens
    cam.location = Vector(loc)
    d = Vector(target) - Vector(loc)
    cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    sc.camera = cam
    return cam


def render(path, w=800, h=800):
    sc = bpy.context.scene
    sc.render.resolution_x = w; sc.render.resolution_y = h
    sc.render.resolution_percentage = 100
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
