import argparse
import json
import math
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import base_scene, make_material, px_per_meter, render_frame, select_only


KEYS = ["width_x_m", "width_y_m", "mean_z_m", "min_z_m", "height_span_m"]
CATEGORIES = ["soft", "medium", "stiff"]


def run_one(item, root, threads):
    p = item["proposal"]
    cat = item["category"]
    sid = item["sample_id"]
    scene, cam, mats = base_scene(threads, target=(0, 0, 1.5), ortho_scale=6.0)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.68, location=(0, 0, 1.15))
    sphere = bpy.context.object
    sphere.data.materials.append(mats["red"])
    select_only(sphere)
    bpy.ops.rigidbody.object_add()
    sphere.rigid_body.type = "PASSIVE"
    sphere.rigid_body.collision_shape = "SPHERE"
    m = sphere.modifiers.new("Collision", "COLLISION")
    sphere.collision.thickness_outer = 0.02

    n = 18
    verts = []
    faces = []
    for j in range(n):
        for i in range(n):
            verts.append(((i / (n - 1) - 0.5) * 2.6, (j / (n - 1) - 0.5) * 2.6, 2.5))
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            faces.append((a, a + 1, a + n + 1, a + n))
    mesh = bpy.data.meshes.new("ClothMesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    cloth = bpy.data.objects.new("Cloth", mesh)
    scene.collection.objects.link(cloth)
    cloth.data.materials.append(mats["cloth"])
    cloth.data.materials.append(mats["dark"])

    vg = cloth.vertex_groups.new(name="Pin")
    vg.add([0, n - 1, (n - 1) * n, n * n - 1], 1.0, "REPLACE")
    cm = cloth.modifiers.new("Cloth", "CLOTH")
    st = cm.settings
    st.quality = 8
    st.mass = 0.3
    st.vertex_group_mass = "Pin"
    st.pin_stiffness = 1.0
    st.tension_stiffness = p["tension"]
    st.compression_stiffness = p["tension"]
    st.shear_stiffness = p["shear"]
    st.bending_stiffness = p["bending"]
    st.tension_damping = p["damping"]
    st.compression_damping = p["damping"]
    st.bending_damping = p["damping"]
    cm.collision_settings.use_collision = True
    cm.collision_settings.distance_min = 0.018
    cm.collision_settings.collision_quality = 4
    cm.collision_settings.use_self_collision = False

    wire = cloth.modifiers.new("Wire", "WIREFRAME")
    wire.thickness = 0.007
    wire.use_replace = False
    wire.material_offset = 1

    sample_frames = [1, 14, 27, 40, 53, 66, 79, 92]
    series = {k: [] for k in KEYS}
    images = []
    for f in range(1, 97):
        scene.frame_set(f)
        if f in sample_frames:
            wire.show_viewport = False
            wire.show_render = False
            bpy.context.view_layer.update()
            deps = bpy.context.evaluated_depsgraph_get()
            ev = cloth.evaluated_get(deps)
            me = ev.to_mesh()
            pts = [ev.matrix_world @ v.co for v in me.vertices]
            ev.to_mesh_clear()
            xs = [q.x for q in pts]
            ys = [q.y for q in pts]
            zs = [q.z for q in pts]
            vals = [max(xs) - min(xs), max(ys) - min(ys), sum(zs) / len(zs), min(zs), max(zs) - min(zs)]
            for k, v in zip(KEYS, vals):
                series[k].append(round(float(v), 6))
            wire.show_viewport = True
            wire.show_render = True
            bpy.context.view_layer.update()
            ip = root / "rendered" / sid / f"frame_{f:03d}.png"
            render_frame(scene, ip)
            images.append(str(ip))

    out = {
        "sample_id": sid,
        "kind": "cloth",
        "category": cat,
        "parameter_target": p["bending"],
        "feature_keys": KEYS,
        "sim_metrics": series,
        "effective_parameters": p,
        "images": images,
        "px_per_m": px_per_meter(scene, cam),
        "backend": "Blender Cloth modifier with collision sphere and pinned corners",
    }
    (root / "records").mkdir(exist_ok=True)
    (root / "records" / f"{sid}.json").write_text(json.dumps(out, indent=2))
    print("CLOTH_DONE", sid, cat, flush=True)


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
