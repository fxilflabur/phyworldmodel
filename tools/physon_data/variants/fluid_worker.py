import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import base_scene, px_per_meter, render_frame, select_only, world_positions


KEYS = ["width_x_m", "width_y_m", "mean_z_m", "height_span_m", "min_z_m"]
CATEGORIES = ["low", "medium", "high"]


def run_one(item, root, threads):
    p = item["proposal"]
    cat = item["category"]
    sid = item["sample_id"]
    scene, cam, mats = base_scene(threads, camera_location=(5.5, -7.5, 5.5), target=(0, 0, 0.8), ortho_scale=5.5, background=(0.08, 0.09, 0.12))
    scene.gravity = (0, 0, -9.81)
    scene.frame_end = 48

    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 1.8))
    domain = bpy.context.object
    domain.scale = (3.4, 3.4, 3.6)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    domain.data.materials.append(mats["water"])
    mod = domain.modifiers.new("Fluid", "FLUID")
    mod.fluid_type = "DOMAIN"
    ds = mod.domain_settings
    ds.domain_type = "LIQUID"
    ds.resolution_max = 32
    ds.use_viscosity = True
    ds.viscosity_value = p["viscosity"]
    ds.use_mesh = True
    ds.cache_type = "ALL"
    cache_dir = Path(f"/tmp/physon_fluid_{sid}")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True)
    ds.cache_directory = str(cache_dir)
    ds.cache_frame_start = 1
    ds.cache_frame_end = 48

    bpy.ops.mesh.primitive_cube_add(size=p["block_size"], location=(p["offset_x"], p["offset_y"], 2.6))
    flow = bpy.context.object
    fm = flow.modifiers.new("FluidFlow", "FLUID")
    fm.fluid_type = "FLOW"
    fm.flow_settings.flow_type = "LIQUID"
    fm.flow_settings.flow_behavior = "GEOMETRY"
    flow.hide_render = True

    select_only(domain)
    bpy.ops.fluid.bake_all()

    sample_frames = [1, 8, 16, 24, 32, 40, 46, 48]
    series = {k: [] for k in KEYS}
    images = []
    for f in sample_frames:
        scene.frame_set(f)
        pts = world_positions(domain)
        if not pts:
            raise RuntimeError(f"No liquid surface vertices for {sid} at frame {f}")
        xs = [q.x for q in pts]
        ys = [q.y for q in pts]
        zs = [q.z for q in pts]
        vals = [max(xs) - min(xs), max(ys) - min(ys), sum(zs) / len(zs), max(zs) - min(zs), min(zs)]
        for k, v in zip(KEYS, vals):
            series[k].append(round(float(v), 6))
        ip = root / "rendered" / sid / f"frame_{f:03d}.png"
        render_frame(scene, ip)
        images.append(str(ip))

    out = {
        "sample_id": sid,
        "kind": "fluid",
        "category": cat,
        "parameter_target": p["viscosity"],
        "feature_keys": KEYS,
        "sim_metrics": series,
        "effective_parameters": {**p, "resolution_max": 32, "domain_type": "LIQUID", "viscosity_setting": "use_viscosity=true"},
        "images": images,
        "px_per_m": px_per_meter(scene, cam),
        "backend": "Blender Mantaflow LIQUID domain, baked ALL cache, Cycles surface mesh render",
        "cache_baked": bool(ds.has_cache_baked_data),
    }
    (root / "records").mkdir(exist_ok=True)
    (root / "records" / f"{sid}.json").write_text(json.dumps(out, indent=2))
    shutil.rmtree(cache_dir, ignore_errors=True)
    print("FLUID_DONE", sid, cat, flush=True)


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
