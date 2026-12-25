from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


def select_only(obj):
    for o in bpy.context.scene.objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def make_material(name, color, roughness=0.45):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = roughness
    return m


def base_scene(threads, camera_location=(0, -9, 5.5), target=(0, 0, 1.0), ortho_scale=7.0, background=(0.16, 0.18, 0.22)):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.render.threads_mode = "FIXED"
    scene.render.threads = threads
    scene.render.resolution_x = 480
    scene.render.resolution_y = 360
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.fps = 60
    scene.gravity = (0, 0, -9.81)
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (*background, 1)
    bg.inputs["Strength"].default_value = 0.8
    scene.world = world

    floor_mat = make_material("Floor", (0.56, 0.58, 0.62), 0.75)
    grid_mat = make_material("Grid", (0.28, 0.30, 0.34), 0.8)
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0))
    floor = bpy.context.object
    floor.data.materials.append(floor_mat)
    for i in range(-6, 7):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(i, 0, 0.004))
        b = bpy.context.object
        b.scale = (0.006, 15, 0.003)
        b.data.materials.append(grid_mat)
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, i, 0.005))
        b = bpy.context.object
        b.scale = (15, 0.006, 0.003)
        b.data.materials.append(grid_mat)

    cd = bpy.data.cameras.new("Camera")
    cd.type = "ORTHO"
    cd.ortho_scale = ortho_scale
    cd.sensor_fit = "HORIZONTAL"
    cam = bpy.data.objects.new("Camera", cd)
    scene.collection.objects.link(cam)
    cam.location = camera_location
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam

    for loc, energy in [((0, -3, 8), 1200), ((-4, 4, 6), 700)]:
        ld = bpy.data.lights.new("Area", "AREA")
        ld.energy = energy
        ld.size = 5
        obj = bpy.data.objects.new("Area", ld)
        scene.collection.objects.link(obj)
        obj.location = loc
        obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()

    mats = {
        "blue": make_material("Blue", (0.03, 0.3, 0.95)),
        "red": make_material("Red", (0.95, 0.06, 0.03)),
        "gold": make_material("Gold", (0.85, 0.52, 0.08)),
        "cloth": make_material("ClothBlue", (0.08, 0.42, 0.85)),
        "water": make_material("WaterBlue", (0.04, 0.42, 0.68), 0.12),
        "dark": make_material("DarkGrid", (0.05, 0.08, 0.14), 0.6),
    }
    if "Transmission Weight" in mats["water"].node_tree.nodes.get("Principled BSDF").inputs:
        mats["water"].node_tree.nodes.get("Principled BSDF").inputs["Transmission Weight"].default_value = 0.25
    return scene, cam, mats


def px_per_meter(scene, cam):
    w = scene.render.resolution_x
    p0 = world_to_camera_view(scene, cam, Vector((0, 0, 0.5)))
    p1 = world_to_camera_view(scene, cam, Vector((1, 0, 0.5)))
    return abs((p1.x - p0.x) * w)


def render_frame(scene, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def world_positions(obj):
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    pts = [ev.matrix_world @ v.co for v in me.vertices]
    ev.to_mesh_clear()
    return pts
