import argparse
import importlib.util
import json
import math
import os
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests

from ..kimi_client import KimiClient
from ..render import image_data_url
from .train_variant import run as train_variant


BLENDER_BIN = os.environ.get("BLENDER_BIN", "/root/p1-ayano-b-1224-2148/blender-4.5.3-linux-x64/blender")
REMOTE_ROOT = os.environ.get("PHYSICS_VARIANT_REMOTE", "/mnt/sfs_turbo/explorations/projects/unreal/datasets/physon_variants")
CATEGORIES = {"rope": ["elastic", "flexible", "stiff"], "cloth": ["soft", "medium", "stiff"], "fluid": ["low", "medium", "high"]}


def ssh_funcs():
    p = Path(__file__).resolve().parents[4] / "tools" / "ssh_h3.py"
    spec = importlib.util.spec_from_file_location("variants_ssh", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.run, m.upload, m.download


def proposals_for(kind, per_class=12, seed=8821):
    rng = np.random.default_rng(seed + len(kind))
    items = []
    for ci, cat in enumerate(CATEGORIES[kind]):
        for j in range(per_class):
            if kind == "rope":
                p = {
                    "stiffness": float(rng.uniform(20, 90)),
                    "damping": float(rng.uniform(0.3, 1.8)),
                    "linear_damping": float(rng.uniform(0.05, 0.4)),
                    "restitution": float(rng.uniform(0.4, 0.9)),
                    "anchor_amp": float(rng.uniform(0.4, 1.0)),
                    "freq": float(rng.uniform(0.55, 1.2)),
                    "phase": float(rng.uniform(0, 3.0)),
                }
            elif kind == "cloth":
                base = {"soft": (5, 2, 0.05), "medium": (20, 10, 0.5), "stiff": (60, 30, 2.0)}[cat]
                p = {
                    "tension": float(base[0] * rng.uniform(0.8, 1.2)),
                    "shear": float(base[1] * rng.uniform(0.8, 1.2)),
                    "bending": float(base[2] * rng.uniform(0.8, 1.2)),
                    "damping": float(rng.uniform(0.5, 2.0)),
                }
            else:
                visc = {"low": 0.01, "medium": 0.15, "high": 0.5}[cat]
                p = {
                    "viscosity": visc,
                    "block_size": float(rng.uniform(0.8, 1.05)),
                    "offset_x": float(rng.uniform(-0.2, 0.2)),
                    "offset_y": float(rng.uniform(-0.2, 0.2)),
                }
            items.append({"sample_id": f"{kind}-{ci}-{j:03d}", "category": cat, "class_index": ci, "proposal": p})
    rng.shuffle(items)
    return items


def annotate_variant(client, rec, image_path, categories):
    kind = rec["kind"]
    desc = {
        "rope": "A 链式绳索，槽位意义不重要，观察整条绳的几何形态与运动。",
        "cloth": "一块四角被固定的布料覆盖在下方的球体上，观察布料包覆与褶皱形态。",
        "fluid": "一团液体从上方落下到平面，观察液体表面网格随时间的摊铺与高度。",
    }[kind]
    keys = rec["feature_keys"]
    prompt = (
        f"{desc} 每张图有 1m 比例尺。类别候选为 {categories}，请不要把类别名当成画面文字（图中没有）。"
        f"请根据8个时间点估计以下几何指标的数值（单位m，其中 span/height 指标为跨度）：{', '.join(keys)}。"
        "输出严格JSON，字段：metrics（对象，每个上述key对应按时间顺序的8个数字），mode_hint（候选类别之一或unknown），confidence（0到1）。不要输出其他字段。"
    )
    content = [
        {"type": "image_url", "image_url": {"url": image_data_url(image_path)}},
        {"type": "text", "text": prompt},
    ]
    last = None
    for attempt in range(3):
        try:
            result = client.chat_json([{"role": "user", "content": content}], max_tokens=3000, reasoning_effort="low")
            data = result["data"]
            metrics = {}
            for k in keys:
                vals = [float(x) for x in data["metrics"][k]]
                if len(vals) != 8 or not all(np.isfinite(vals)):
                    raise ValueError(f"bad metric {k}: {vals}")
                metrics[k] = vals
            hint = str(data.get("mode_hint", "unknown")).lower()
            if hint not in categories:
                hint = "unknown"
            return {
                "valid": True,
                "metrics": metrics,
                "mode_hint": hint,
                "confidence": float(np.clip(data.get("confidence", 0.5), 0, 1)),
                "raw_content": result["raw_content"],
                "usage": result["usage"],
            }
        except Exception as exc:
            last = exc
            time.sleep(1 + attempt)
    return {"valid": False, "error": str(last)}


def run(out_dir, per_class=12, vlm_workers=6, downstream_only=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_ssh, upload, download = ssh_funcs()
    remote_code = f"{REMOTE_ROOT}/code"
    run_ssh(f"mkdir -p {remote_code}", timeout=30)
    variant_dir = Path(__file__).resolve().parent
    for name in ["common.py", "rope_worker.py", "cloth_worker.py", "fluid_worker.py", "variant_montage.py"]:
        upload(str(variant_dir / name), remote_code)

    kinds = ["rope", "cloth", "fluid"]
    items_map = {k: proposals_for(k, per_class) for k in kinds}
    jobs = []
    cpu_index = 0
    for kind in kinds:
        root = f"{REMOTE_ROOT}/{kind}"
        run_ssh(f"mkdir -p {root}/logs", timeout=30)
        pp = out_dir / f"{kind}_proposals.json"
        pp.write_text(json.dumps(items_map[kind], indent=2))
        upload(str(pp), remote_code)
        wcount = 2 if kind != "fluid" else 4
        for w in range(wcount):
            cpu0 = 160 + cpu_index * 4
            cpu_index += 1
            cpus = f"{cpu0}-{cpu0 + 3}"
            log = f"{root}/logs/w_{w}.log"
            cmd = (
                f"OMP_NUM_THREADS=4 timeout 1500s taskset -c {cpus} {BLENDER_BIN} -b --factory-startup "
                f"-P {remote_code}/{kind}_worker.py -- "
                f"--proposals {remote_code}/{kind}_proposals.json --out {root} --worker {w} --workers {wcount} --threads 4 "
                f"> {log} 2>&1; echo $? > {root}/logs/w_{w}.rc; tail -n 3 {log}"
            )
            jobs.append((kind, w, cmd))

    t0 = time.time()
    if not downstream_only:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futs = [pool.submit(run_ssh, cmd, 1700, False) for _, _, cmd in jobs]
            for f in as_completed(futs):
                print("REMOTE_JOB", f.result()[0], flush=True)
    for kind in kinds:
        root = f"{REMOTE_ROOT}/{kind}"
        rc_text = run_ssh(f"cat {root}/logs/w_*.rc | sort | uniq -c", timeout=30, check=False)[1]
        print("RC_SUMMARY", kind, rc_text.strip())
        print(run_ssh(f"python3 {remote_code}/variant_montage.py --root {root}", timeout=120, check=False))

    # Download records and montages in one archive
    archive_remote = f"{REMOTE_ROOT}/variant_results.tar.gz"
    run_ssh(
        f"cd {REMOTE_ROOT} && tar -czf {archive_remote} rope/records rope/montages cloth/records cloth/montages fluid/records fluid/montages",
        timeout=120,
    )
    archive_local = out_dir / "variant_results.tar.gz"
    download(archive_remote, str(archive_local))
    with tarfile.open(archive_local, "r:gz") as tf:
        tf.extractall(out_dir, filter="data")

    client = KimiClient()
    all_results = {}
    for kind in kinds:
        categories = CATEGORIES[kind]
        records = [json.loads(p.read_text()) for p in sorted((out_dir / kind / "records").glob("*.json"))]
        ann_path = out_dir / kind / "annotations.json"
        annotations = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.exists() else {}
        pending = [r for r in records if not annotations.get(r["sample_id"], {}).get("valid")]
        if pending:
            with ThreadPoolExecutor(max_workers=vlm_workers) as pool:
                futs = {pool.submit(annotate_variant, client, r, out_dir / kind / r["montage_file"], categories): r for r in pending}
                done = 0
                for fut in as_completed(futs):
                    r = futs[fut]
                    try:
                        annotations[r["sample_id"]] = fut.result()
                    except Exception as exc:
                        annotations[r["sample_id"]] = {"valid": False, "error": str(exc)}
                    done += 1
                    if done % 6 == 0 or done == len(pending):
                        ann_path.write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8")
                        print(f"{kind} VLM {done}/{len(pending)}", flush=True)
        valid_records = []
        for r in records:
            r["vlm_observation"] = annotations.get(r["sample_id"], {"valid": False})
            if r["vlm_observation"].get("valid"):
                valid_records.append(r)
        (out_dir / kind / "dataset.json").write_text(json.dumps(records), encoding="utf-8")
        parameter_name = None if kind == "rope" else ("bending_stiffness" if kind == "cloth" else "viscosity")
        if len(valid_records) >= 12:
            all_results[kind] = train_variant(valid_records, categories, out_dir / kind / "training", parameter_name)
        else:
            all_results[kind] = {"error": f"too few valid VLM annotations: {len(valid_records)}"}

    summary = {
        "wall_seconds_total": round(time.time() - t0, 1),
        "remote_root": REMOTE_ROOT,
        "local_root": str(out_dir),
        "per_class_proposals": per_class,
        "results": all_results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-class", type=int, default=12)
    parser.add_argument("--vlm-workers", type=int, default=6)
    parser.add_argument("--downstream-only", action="store_true")
    a = parser.parse_args()
    run(a.out, a.per_class, a.vlm_workers, a.downstream_only)
