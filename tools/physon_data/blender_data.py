import argparse
import json
import os
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .generate import annotate_one
from .kimi_client import KimiClient
from .sim_backend import MODES
from .train import train


BLENDER_BIN = os.environ.get("BLENDER_BIN", "/root/p1-ayano-b-1224-2148/blender-4.5.3-linux-x64/blender")
REMOTE_BASE = os.environ.get("BLENDER_REMOTE_BASE", "/mnt/sfs_turbo/explorations/projects/unreal")
REMOTE_DATA_NAME = "physon_blender_pilot_v0"


def write_json_atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def annotate_dataset(out_dir, samples, workers):
    ann_path = out_dir / "annotations.json"
    annotations = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.exists() else {}
    pending = [s for s in samples if not annotations.get(s["sample_id"], {}).get("valid")]
    client = KimiClient()
    if pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(annotate_one, client, s, out_dir / s["image_file"]): s for s in pending}
            done = 0
            for fut in as_completed(futures):
                s = futures[fut]
                try:
                    annotations[s["sample_id"]] = fut.result()
                except Exception as exc:
                    annotations[s["sample_id"]] = {"valid": False, "error": str(exc)}
                done += 1
                if done % 4 == 0 or done == len(pending):
                    write_json_atomic(ann_path, annotations)
                    print(f"VLM annotations: {done}/{len(pending)}", flush=True)
    for s in samples:
        s["vlm_observation"] = annotations.get(s["sample_id"], {"valid": False})
    write_json_atomic(out_dir / "dataset.json", samples)
    return sum(s["vlm_observation"].get("valid", False) for s in samples)


def run_blender_pipeline(out_dir, proposals_path, workers=4, vlm_workers=6, skip_vlm=False, skip_sim=False):
    import importlib.util

    ssh_path = Path(__file__).resolve().parents[3] / "tools" / "ssh_h3.py"
    spec = importlib.util.spec_from_file_location("physon_ssh_h3", ssh_path)
    ssh_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ssh_module)
    download, run, upload = ssh_module.download, ssh_module.run, ssh_module.upload

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    remote_out = f"{REMOTE_BASE}/datasets/{REMOTE_DATA_NAME}"
    remote_code = f"{REMOTE_BASE}/code"
    run(f"mkdir -p {remote_out} {remote_code}")
    raw_proposals = json.loads(Path(proposals_path).read_text(encoding="utf-8"))
    proposals = [
        {
            "proposal": item["proposal"],
            "proposal_source": item.get("proposal_source", "existing_proposal"),
            "sample_id": f"pilot-{i:04d}",
            "proposal_index": i,
        }
        for i, item in enumerate(raw_proposals)
    ]
    local_proposals = out_dir / "proposals.json"
    write_json_atomic(local_proposals, proposals)
    upload(str(local_proposals), remote_code)
    upload(str(Path(__file__).parent / "blender_worker.py"), remote_code)
    upload(str(Path(__file__).parent / "blender_postprocess.py"), remote_code)

    if not skip_sim:
        def worker(i):
            log = f"{remote_out}/logs/worker_{i}.log"
            cmd = (
                f"mkdir -p {remote_out}/logs && "
                f"timeout 1200s {BLENDER_BIN} -b --factory-startup "
                f"-P {remote_code}/blender_worker.py -- "
                f"--proposals {remote_code}/proposals.json --out {remote_out} "
                f"--worker {i} --workers {workers} --threads 12 > {log} 2>&1; "
                f"echo $? > {remote_out}/logs/worker_{i}.rc; tail -n 5 {log}"
            )
            rc, out, err = run(cmd, timeout=1300, check=False)
            rc_file = run(f"cat {remote_out}/logs/worker_{i}.rc 2>/dev/null || echo missing", timeout=20, check=False)[1]
            return i, rc, rc_file.strip(), out[-2000:], err[-1000:]

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(worker, i) for i in range(workers)]
            for fut in as_completed(futs):
                print("WORKER_RESULT", fut.result(), flush=True)
        print(f"Blender parallel wall seconds: {time.time() - t0:.1f}", flush=True)
        print(run(f"python3 {remote_code}/blender_postprocess.py --root {remote_out}", timeout=120, check=False))
    else:
        print(run(f"python3 {remote_code}/blender_postprocess.py --root {remote_out}", timeout=120, check=False))

    archive_remote = f"{remote_out}/../{REMOTE_DATA_NAME}_results.tar.gz"
    run(f"cd {remote_out} && tar -czf {archive_remote} simulations montages cv_observations.json", timeout=120)
    archive_local = out_dir / "blender_results.tar.gz"
    download(archive_remote, str(archive_local))
    with tarfile.open(archive_local, "r:gz") as tf:
        tf.extractall(out_dir, filter="data")

    cv_map = json.loads((out_dir / "cv_observations.json").read_text(encoding="utf-8"))
    samples = []
    for item in proposals:
        sample_id = item["sample_id"]
        sim = json.loads((out_dir / "simulations" / f"{sample_id}.json").read_text(encoding="utf-8"))
        cv = cv_map[sample_id]
        mode = sim["link_truth"]["link_type"]
        lt = dict(sim["link_truth"], mode_index=MODES.index(mode))
        samples.append({
            "sample_id": sample_id,
            "proposal_index": item["proposal_index"],
            "proposal_source": item.get("proposal_source", "existing_proposal"),
            "proposal": item["proposal"],
            "tracking_intention": {"slots": ["A", "B"], "slot_count": 2, "hidden_link": True},
            "link_truth": lt,
            "frames": sim["frames"],
            "effective_parameters": sim["effective_parameters"],
            "image_file": cv["montage_file"],
            "cv_observation": cv,
        })

    fallback_frames = sum(s["cv_observation"].get("fallback_frames", 0) for s in samples)
    manifest = {
        "dataset_name": out_dir.name,
        "sim_backend": "blender_bullet",
        "renderer": "Blender 4.5.3 Cycles CPU headless",
        "remote_server": os.environ.get("SCV_SSH_HOST", "121.36.230.20"),
        "remote_dataset_dir": remote_out,
        "sample_count": len(samples),
        "cv_fallback_frames_total": fallback_frames,
        "proposal_source_counts": {s: sum(x["proposal_source"] == s for x in samples) for s in sorted({x["proposal_source"] for x in samples})},
        "created_unix": time.time(),
        "note": "Physical trajectories and rendered images are from Blender Bullet and Cycles; no hand-written trajectory labels.",
    }
    write_json_atomic(out_dir / "manifest.json", manifest)
    valid = annotate_dataset(out_dir, samples, vlm_workers) if not skip_vlm else sum(False for _ in samples)
    result = {"manifest": manifest, "vlm_valid": valid}
    if not skip_vlm and valid >= 30:
        result["training"] = train(out_dir / "dataset.json", out_dir / "training")
    write_json_atomic(out_dir / "run_summary.json", result)
    print(json.dumps(result, ensure_ascii=False)[:6000], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--proposals", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--vlm-workers", type=int, default=6)
    parser.add_argument("--skip-vlm", action="store_true")
    parser.add_argument("--skip-sim", action="store_true")
    args = parser.parse_args()
    run_blender_pipeline(args.out, args.proposals, args.workers, args.vlm_workers, args.skip_vlm, args.skip_sim)
