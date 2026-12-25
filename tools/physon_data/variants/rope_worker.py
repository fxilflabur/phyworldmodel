import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import base_scene, px_per_meter, render_frame, select_only, world_positions


KEYS = ["end_to_end_m", "span_x_m", "span_z_m", "min_z_m", "max_z_m"]
CATEGORIES = ["elastic", "flexible", "stiff"]


def add_link(a, b, category, stiffness, damping):
    con = bpy.data.objects.new("RopeLink", None)
    bpy.context.scene.collection.objects.link(con)
    con.location = (a.location + b.location) * 0.5
    select_only(con)
    bpy.ops.rigidbody.constraint_add()
    rc = con.rigid_body_constraint
    rc.object1 = a
    rc.object2 = b
    if category == "flexible":
        rc.type = "POINT"
    elif category == "elastic":
        rc.type = "GENERIC_SPRING"
        for axis in ("x", "y", "z"):
            setattr(rc, f"use_spring_{axis}", axis == "x")
            setattr(rc, f"use_spring_ang_{axis}", False)
        rc.spring_stiffness_x = stiffness
        rc.spring_damping_x = damping
    else:
        rc.type = "FIXED"


def run_one(item, root, threads):
    p = item["proposal"]
    cat = item["category"]
    sid = item["sample_id"]
    scene, cam, mats = base_scene(threads, target=(0, 0, 2.0), ortho_scale=7.0)
    scene.gravity = (0, 0, -9.81)

    n = 8
    spacing = 0.42
    x_start = -(n - 1) * spacing * 0.5
    z_start = 3.1
    parts = []
    for i in range(n):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x_start + i * spacing, 0, z_start))
        o = bpy.context.object
        o.scale = (0.32, 0.13, 0.13)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        o.name = f"Link_{i}"
        o.data.materials.append(mats["blue"] if i == 0 else mats["red"] if i == n - 1 else mats["gold"])
        select_only(o)
        bpy.ops.rigidbody.object_add()
        o.rigid_body.mass = 0.12
        o.rigid_body.collision_shape = "BOX"
        o.rigid_body.friction = 0.2
        o.rigid_body.restitution = p["restitution"]
        o.rigid_body.linear_damping = p["linear_damping"]
        o.rigid_body.angular_damping = 0.2
        o.rigid_body.kinematic = (i == 0)
        parts.append(o)

    for f in range(1, 97):
        t = (f - 1) / 60.0
        x = x_start + 0.35 * math.sin(2 * math.pi * p["freq"] * t)
        z = z_start + p["anchor_amp"] * math.sin(2 * math.pi * p["freq"] * t)
        parts[0].location = (x, 0, z)
        parts[0].keyframe_insert(data_path="location", frame=f)

    for i, o in enumerate(parts):
        o.location = (x_start + i * spacing, 0, z_start)
    bpy.context.view_layer.update()

    for i in range(n - 1):
        add_link(parts[i], parts[i + 1], cat, p["stiffness"], p["damping"])
    if scene.rigidbody_world is None:
        bpy.ops.rigidbody.world_add()
    scene.rigidbody_world.enabled = True
    scene.rigidbody_world.substeps_per_frame = 20
    scene.rigidbody_world.solver_iterations = 30
    scene.rigidbody_world.time_scale = 1.0

    sample_frames = [1, 14, 27, 40, 53, 66, 79, 92]
    series = {k: [] for k in KEYS}
    images = []
    for f in range(1, 97):
        scene.frame_set(f)
        if f in sample_frames:
            pts = [o.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.translation for o in parts]
            xs = [q.x for q in pts]
            zs = [q.z for q in pts]
            d2e = (pts[-1] - pts[0]).length
            vals = [d2e, max(xs) - min(xs), max(zs) - min(zs), min(zs), max(zs)]
            for k, v in zip(KEYS, vals):
                series[k].append(round(float(v), 6))
            ip = root / "rendered" / sid / f"frame_{f:03d}.png"
            render_frame(scene, ip)
            images.append(str(ip))

    out = {
        "sample_id": sid,
        "kind": "rope",
        "category": cat,
        "parameter_target": p["stiffness"],
        "feature_keys": KEYS,
        "sim_metrics": series,
        "effective_parameters": p,
        "images": images,
        "px_per_m": px_per_meter(scene, cam),
        "backend": "Blender Bullet rigid chain + POINT/GENERIC_SPRING/FIXED links",
    }
    (root / "records").mkdir(exist_ok=True)
    (root / "records" / f"{sid}.json").write_text(json.dumps(out, indent=2))
    print("ROPE_DONE", sid, cat, flush=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    p = argparse.ArgumentParser()
    p.add_argument("--proposals", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args(argv)
    root = Path(a.out)
    items = json.loads(Path(a.proposals).read_text())
    for i, item in enumerate(items):
        if i % a.workers == a.worker:
            run_one(item, root, a.threads)


if __name__ == "__main__":
    main()
