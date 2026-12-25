import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


MODES = ("free", "spring", "rigid")


def args_after_double_dash():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--proposals", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=8)
    return p.parse_args(argv)


def select_only(obj):
    for other in bpy.context.scene.objects:
        other.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def make_material(name, color, roughness=0.45):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1.0)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    return m


def create_scene(threads):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.render.threads_mode = "FIXED"
    scene.render.threads = threads
    scene.render.resolution_x = 480
    scene.render.resolution_y = 300
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.fps = 60
    scene.frame_start = 1
    scene.frame_end = 96
    scene.gravity = (0.0, 0.0, 0.0)

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.16, 0.18, 0.22, 1.0)
    bg.inputs["Strength"].default_value = 0.8
    scene.world = world

    blue = make_material("SlotA_blue", (0.03, 0.30, 0.95))
    red = make_material("SlotB_red", (0.95, 0.05, 0.03))
    grey = make_material("Floor", (0.55, 0.58, 0.62), 0.7)
    dark = make_material("Grid", (0.28, 0.30, 0.34), 0.8)

    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0))
    floor = bpy.context.object
    floor.data.materials.append(grey)
    for i in range(-6, 7):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(i * 1.0, 0, 0.005))
        bar = bpy.context.object
        bar.scale = (0.008, 15, 0.004)
        bar.data.materials.append(dark)
    for i in range(-6, 7):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, i * 1.0, 0.006))
        bar = bpy.context.object
        bar.scale = (15, 0.008, 0.004)
        bar.data.materials.append(dark)

    return scene, blue, red


def make_bodies(scene, blue, red, proposal, rest_gap):
    x0 = -0.6
    freq = 0.7 + (int(proposal.get("seed_hint", 0)) % 11) * 0.07
    phase = (int(proposal.get("seed_hint", 0)) % 7) * 0.37
    amp = max(0.35, min(1.4, 0.45 + abs(proposal["relative_velocity"]) * 0.65))
    drift = proposal["relative_velocity"] * 0.15
    mass_ratio = proposal["mass_ratio"]
    restitution = proposal["restitution"]

    def ax(t):
        return x0 + amp * math.sin(2 * math.pi * freq * t + phase) + drift * t

    bpy.ops.mesh.primitive_cube_add(size=0.6, location=(ax(0), 0, 0.6))
    a = bpy.context.object
    a.name = "A"
    a.data.materials.append(blue)
    select_only(a)
    bpy.ops.rigidbody.object_add()
    a.rigid_body.mass = 1.5
    a.rigid_body.kinematic = True
    a.rigid_body.friction = 0.2
    a.rigid_body.restitution = restitution
    a.rigid_body.collision_shape = "BOX"

    bx = ax(0) + rest_gap
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.32, location=(bx, 0, 0.6))
    b = bpy.context.object
    b.name = "B"
    b.data.materials.append(red)
    select_only(b)
    bpy.ops.rigidbody.object_add()
    b.rigid_body.mass = 1.5 * mass_ratio
    b.rigid_body.kinematic = False
    b.rigid_body.friction = 0.2
    b.rigid_body.restitution = restitution
    b.rigid_body.collision_shape = "SPHERE"

    for f in range(1, 97):
        t = (f - 1) / 60.0
        a.location = (ax(t), 0, 0.6)
        a.keyframe_insert(data_path="location", frame=f)

    return a, b


def add_link(a, b, mode, stiffness, damping):
    con = bpy.data.objects.new("HiddenLink_" + mode, None)
    bpy.context.scene.collection.objects.link(con)
    mid = (a.location + b.location) * 0.5
    con.location = (mid.x, 0, 0.6)
    select_only(con)
    bpy.ops.rigidbody.constraint_add()
    rc = con.rigid_body_constraint
    rc.object1 = a
    rc.object2 = b
    if mode == "free":
        con.hide_render = True
        bpy.data.objects.remove(con, do_unlink=True)
        return None
    if mode == "spring":
        rc.type = "GENERIC_SPRING"
        for axis in ("x", "y", "z"):
            setattr(rc, f"use_spring_{axis}", axis == "x")
            setattr(rc, f"use_spring_ang_{axis}", False)
        rc.spring_stiffness_x = stiffness
        rc.spring_damping_x = damping
    else:
        rc.type = "FIXED"
    return con


def add_camera_and_lights(scene):
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 8.0
    cam_data.sensor_fit = "HORIZONTAL"
    cam = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam)
    cam.location = (0, -9, 5)
    target = Vector((0, 0, 0.6))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam

    for loc, energy, size in [((0, -2, 7), 1100, 5.0), ((-4, 3, 5), 600, 4.0)]:
        ld = bpy.data.lights.new("Area", "AREA")
        ld.energy = energy
        ld.size = size
        obj = bpy.data.objects.new("Area", ld)
        scene.collection.objects.link(obj)
        obj.location = loc
        obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()
    return cam


def project_positions(scene, cam, positions):
    width = scene.render.resolution_x
    height = scene.render.resolution_y
    deps = bpy.context.evaluated_depsgraph_get()
    out = {}
    for name, obj in positions.items():
        pos = obj.evaluated_get(deps).matrix_world.translation.copy()
        co = world_to_camera_view(scene, cam, pos)
        out[name] = {
            "world": [round(float(pos.x), 6), round(float(pos.y), 6), round(float(pos.z), 6)],
            "px": round(float(co.x * width), 3),
            "py": round(float((1.0 - co.y) * height), 3),
        }
    p0 = world_to_camera_view(scene, cam, Vector((0, 0, 0.6)))
    p1 = world_to_camera_view(scene, cam, Vector((1, 0, 0.6)))
    out["px_per_m"] = round(abs((p1.x - p0.x) * width), 6)
    return out


def run_one(item, out_dir, threads):
    proposal = item["proposal"]
    sample_id = item["sample_id"]
    t0 = time.time()
    scene, blue, red = create_scene(threads)
    if scene.rigidbody_world is None:
        bpy.ops.rigidbody.world_add()
    scene.rigidbody_world.enabled = True
    scene.rigidbody_world.substeps_per_frame = 20
    scene.rigidbody_world.solver_iterations = 30
    scene.rigidbody_world.time_scale = 1.0

    mode = proposal["link_mode"]
    rest_gap = proposal["rest_gap"] + proposal["gap_offset"]
    rest_gap = max(0.75, rest_gap)
    damping_ratio = proposal["damping_ratio"]
    m_eff = 1.5 * (1.5 * proposal["mass_ratio"]) / (1.5 + 1.5 * proposal["mass_ratio"])
    stiffness = proposal["stiffness"] if mode == "spring" else 0.0
    damping = 2.0 * damping_ratio * math.sqrt(max(stiffness, 1.0) * m_eff) if mode == "spring" else 0.0

    a, b = make_bodies(scene, blue, red, proposal, rest_gap)
    add_link(a, b, mode, stiffness, damping)
    cam = add_camera_and_lights(scene)

    sample_frames = [1, 14, 27, 40, 53, 66, 79, 92]
    records = []
    frames_dir = out_dir / "rendered" / sample_id
    frames_dir.mkdir(parents=True, exist_ok=True)
    for f in range(1, 97):
        scene.frame_set(f)
        if f in sample_frames:
            proj = project_positions(scene, cam, {"A": a, "B": b})
            gap = math.hypot(proj["B"]["world"][0] - proj["A"]["world"][0], proj["B"]["world"][1] - proj["A"]["world"][1])
            image_path = frames_dir / f"frame_{f:03d}.png"
            scene.render.filepath = str(image_path)
            bpy.ops.render.render(write_still=True)
            records.append({
                "frame": f,
                "time_s": round((f - 1) / 60.0, 6),
                "x_a_m": proj["A"]["world"][0],
                "x_b_m": proj["B"]["world"][0],
                "y_a_m": proj["A"]["world"][1],
                "y_b_m": proj["B"]["world"][1],
                "gap_m": round(gap, 6),
                "a_px": [proj["A"]["px"], proj["A"]["py"]],
                "b_px": [proj["B"]["px"], proj["B"]["py"]],
                "px_per_m": proj["px_per_m"],
                "image_file": str(image_path),
            })
    for i, rec in enumerate(records):
        prev = records[max(0, i - 1)]
        nxt = records[min(len(records) - 1, i + 1)]
        dt = max(nxt["time_s"] - prev["time_s"], 1e-6)
        rec["v_a_m_s"] = round((nxt["x_a_m"] - prev["x_a_m"]) / dt, 6)
        rec["v_b_m_s"] = round((nxt["x_b_m"] - prev["x_b_m"]) / dt, 6)

    result = {
        "backend": "blender_bullet",
        "simulator_version": "Blender 4.5.3 Bullet rigid body; Cycles CPU renderer",
        "link_truth": {
            "link_type": mode,
            "stiffness_n_m": stiffness,
            "stiffness_source": "blender_rigid_body_constraint",
        },
        "effective_parameters": {
            "constraint_type": "NONE" if mode == "free" else "GENERIC_SPRING" if mode == "spring" else "FIXED",
            "spring_stiffness_x": stiffness,
            "spring_damping_x": damping,
            "rest_gap_initial_m": rest_gap,
            "kinematic_driver": "A position keyframes, B rigid body response",
            "substeps_per_frame": 20,
            "solver_iterations": 30,
        },
        "frames": records,
        "elapsed_s": round(time.time() - t0, 3),
    }
    sim_dir = out_dir / "simulations"
    sim_dir.mkdir(exist_ok=True)
    (sim_dir / f"{sample_id}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"SIM_DONE {sample_id} {mode} {result['elapsed_s']}s", flush=True)


def main():
    args = args_after_double_dash()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = json.loads(Path(args.proposals).read_text(encoding="utf-8"))
    for i, item in enumerate(items):
        if i % args.workers != args.worker:
            continue
        run_one(item, out_dir, args.threads)


if __name__ == "__main__":
    main()
