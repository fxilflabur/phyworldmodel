import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np


N = 16
MASS_FACTOR = [1.25, 0.8, 1.0, 1.0]
DAMP_FACTOR = [0.6, 0.3, 2.0, 1.0]
K_FACTOR = [1.2, 0.7, 1.0, 1.0]


def layout_and_edges(topology):
    pts, edges = [], []
    if topology == "grid":
        for r in range(4):
            for c in range(4):
                pts.append(((c - 1.5) * 0.5, 0.0, (r - 1.5) * 0.5 + 2.0))
        for r in range(4):
            for c in range(4):
                i = r * 4 + c
                if c < 3:
                    edges.append((i, i + 1))
                if r < 3:
                    edges.append((i, i + 4))
    elif topology == "star":
        pts = [(0, 0, 2.0)]
        for i in range(N - 1):
            a = 2 * math.pi * i / (N - 1)
            pts.append((1.4 * math.cos(a), 0.0, 2.0 + 1.4 * math.sin(a)))
        edges = [(0, i) for i in range(1, N)]
    elif topology == "branch":
        pts = [(0, 0, 2.0)]
        for i in range(1, N):
            ring = 1 if i <= 4 else 2
            a = i * 2.39996
            rad = 0.65 if ring == 1 else 1.3
            pts.append((rad * math.cos(a), 0.0, 2.0 + rad * math.sin(a)))
        edges = [(i % 4 + 1, i + 1) if i < 8 else (i % 4 + 1, i + 1) for i in range(1, N)]
        edges = []
        for i in range(1, N):
            parent = 0 if i <= 4 else (i % 4) + 1
            edges.append((parent, i))
    else:
        for i in range(N):
            a = 2 * math.pi * i / N
            pts.append((1.3 * math.cos(a), 0.0, 2.0 + 1.3 * math.sin(a)))
        edges = [(i, (i + 1) % N) for i in range(N)]
        for i in range(0, N, 2):
            edges.append((i, (i + 4) % N))
    return pts, edges


def select_only(obj):
    for o in bpy.context.scene.objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def add_link(a, b, kind, k, c, mid):
    con = bpy.data.objects.new("L", None)
    bpy.context.scene.collection.objects.link(con)
    con.location = mid
    select_only(con)
    bpy.ops.rigidbody.constraint_add()
    rc = con.rigid_body_constraint
    rc.object1 = a
    rc.object2 = b
    if kind == 0:
        rc.type = "POINT"
    elif kind == 1:
        rc.type = "GENERIC_SPRING"
        for axis in ("x", "y", "z"):
            setattr(rc, f"use_spring_{axis}", True)
            setattr(rc, f"use_spring_ang_{axis}", False)
            setattr(rc, f"spring_stiffness_{axis}", k)
            setattr(rc, f"spring_damping_{axis}", c)
    else:
        rc.type = "FIXED"


def run_scene(spec, out_dir):
    p = spec["proposal"]
    pack = spec["prior_pack"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.frame_start = 1
    scene.frame_end = 60
    scene.gravity = (0, 0, -1.0)

    roles = pack["node_roles"]
    conf = pack["prior_confidence"]
    pts, edges = layout_and_edges(spec["topology"])
    amp, freq = p["amplitude"], p["frequency"]
    drivers = {0: True, 1: p["second_driver"]}

    def dpos(idx, t):
        x, y, z = pts[idx]
        return (x + amp * math.sin(2 * math.pi * freq * t), y, z + 0.6 * amp * math.sin(2 * math.pi * freq * 0.8 * t))

    shapes = []
    objs = []
    for i in range(N):
        pos = dpos(i, 0.0) if i in drivers else pts[i]
        shape_id = i % 4
        if shape_id == 0:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=8, radius=0.11, location=pos)
        elif shape_id == 1:
            bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.06, depth=0.26, location=pos)
        elif shape_id == 2:
            bpy.ops.mesh.primitive_cube_add(size=1, location=pos)
            bpy.context.object.scale = (0.22, 0.035, 0.22)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        else:
            bpy.ops.mesh.primitive_cube_add(size=0.2, location=pos)
        o = bpy.context.object
        select_only(o)
        bpy.ops.rigidbody.object_add()
        o.rigid_body.mass = p["mass"] * MASS_FACTOR[roles[i]]
        o.rigid_body.kinematic = i in drivers
        o.rigid_body.linear_damping = 0.05 + 0.1 * DAMP_FACTOR[roles[i]]
        o.rigid_body.angular_damping = 0.3
        o.rigid_body.friction = 0.2
        o.rigid_body.restitution = p["restitution"]
        o.rigid_body.collision_shape = "SPHERE" if shape_id == 0 else "CAPSULE" if shape_id == 1 else "BOX"
        shapes.append(shape_id)
        objs.append(o)

    for i in drivers:
        for f in range(1, 61):
            t = (f - 1) / 30.0
            objs[i].location = dpos(i, t)
            objs[i].keyframe_insert(data_path="location", frame=f)
    for i, o in enumerate(objs):
        o.location = dpos(i, 0.0) if i in drivers else pts[i]
    bpy.context.view_layer.update()

    if scene.rigidbody_world is None:
        bpy.ops.rigidbody.world_add()
    scene.rigidbody_world.enabled = True
    scene.rigidbody_world.substeps_per_frame = 16
    scene.rigidbody_world.solver_iterations = 30

    kinds, ks, cs = [], [], []
    for a, b in edges:
        kind = int(p["allowed_kinds"][len(kinds) % len(p["allowed_kinds"])])
        k = p["stiffness"] * (K_FACTOR[roles[a]] + K_FACTOR[roles[b]]) * 0.5
        c = p["damping"] * (DAMP_FACTOR[roles[a]] + DAMP_FACTOR[roles[b]]) * 0.5
        mid = tuple(0.5 * (pts[a][j] + pts[b][j]) for j in range(3))
        add_link(objs[a], objs[b], kind, k, c, mid)
        kinds.append(kind)
        ks.append(k)
        cs.append(c)

    pos = np.zeros((60, N, 3), dtype=np.float32)
    for f in range(1, 61):
        scene.frame_set(f)
        deps = bpy.context.evaluated_depsgraph_get()
        for i, o in enumerate(objs):
            pos[f - 1, i] = np.array(o.evaluated_get(deps).matrix_world.translation, dtype=np.float32)

    vel = np.zeros_like(pos)
    dt = 1 / 30.0
    vel[0] = (pos[1] - pos[0]) / dt
    vel[-1] = (pos[-1] - pos[-2]) / dt
    vel[1:-1] = (pos[2:] - pos[:-2]) / (2 * dt)

    out = {
        "positions": pos,
        "velocities": vel,
        "mass": np.array([o.rigid_body.mass for o in objs], dtype=np.float32),
        "driver_mask": np.array([1.0 if i in drivers else 0.0 for i in range(N)], dtype=np.float32),
        "prior_role": np.array(roles, dtype=np.int64),
        "prior_conf": np.array(conf, dtype=np.float32),
        "edge_src": np.array([a for a, _ in edges], dtype=np.int64),
        "edge_dst": np.array([b for _, b in edges], dtype=np.int64),
        "edge_kind": np.array(kinds, dtype=np.int64),
        "edge_stiffness": np.array(ks, dtype=np.float32),
        "edge_damping": np.array(cs, dtype=np.float32),
        "topology": np.array(spec["topology"]),
        "scene_id": np.array(spec["scene_id"]),
        "shape": np.array(shapes, dtype=np.int64),
    }
    np.savez_compressed(out_dir / f"scene_{spec['scene_id']}.npz", **out)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    items = json.loads(Path(a.manifest).read_text())
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, item in enumerate(items):
        if i % a.workers == a.worker:
            run_scene(item, out_dir)
            print("SCENE_DONE", item["scene_id"], flush=True)


if __name__ == "__main__":
    main()
