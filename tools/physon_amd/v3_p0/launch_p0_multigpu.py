"""8-GPU Longest-Job-First Dynamic Coordinator for Physon-AMD v0.3 P0 (25 Jobs = 5 Seeds x 5 Arms)."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

LEASE_PY = "/opt/explorations/runs/wm04-realscene02-pilot-20261225/source/lease.py"
TORCH_PY = "/opt/explorations/venv/bin/python"
SEEDS = (42, 43, 44, 45, 46)


def count_free_gpus():
    out_procs = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader,nounits"], text=True, timeout=15
    )
    busy = {x.strip() for x in out_procs.splitlines() if x.strip()}
    out_gpus = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True, timeout=15
    )
    free = []
    for line in out_gpus.splitlines():
        if not line.strip():
            continue
        i, uid, mem, util = [x.strip() for x in line.split(",")]
        idx = int(i)
        reserved = any((Path("/opt/explorations/logs") / f"gpu-{idx}.{s}").exists() for s in ("reserve", "reserved", "reservation"))
        if (uid not in busy) and (not reserved) and int(mem) < 512 and int(util) <= 10:
            free.append(idx)
    return free


def build_ljf_queue():
    # Ordered longest-first: Oracle & L4 QKV -> L3 MP -> L2 MLP -> L1 Logistic
    jobs = []
    for arm, est in (
        ("Oracle_WithBCrit", 60),
        ("L4_FineQKV_v02", 60),
        ("L3_FineMP_NoQKV", 45),
        ("L2_EdgeMLP_AllFeat", 30),
        ("L1_Logistic_AllFeat", 15),
    ):
        for s in SEEDS:
            jobs.append(dict(id=f"{arm}_s{s}", arm=arm, seed=s, est_s=est, status="pending"))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-gpus", type=int, default=8)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--preds-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    queue_path = out_dir / "records/p0_queue.json"
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "records/p0_jobs").mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    free_gpus = count_free_gpus()
    n_workers = min(args.max_gpus, len(free_gpus), 8)
    if n_workers < 1:
        raise RuntimeError(f"No free GPUs available (detected: {free_gpus})")

    jobs = build_ljf_queue()
    queue_path.write_text(
        json.dumps(dict(created_at=time.time(), free_gpus_at_start=free_gpus, n_workers=n_workers, jobs=jobs), indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"LAUNCHING {n_workers} dynamic workers across free GPUs {free_gpus} for {len(jobs)} P0 ladder jobs", flush=True)

    # Single persistent zero-fork GPU telemetry daemon
    telem_csv = out_dir / "records/p0_gpu_telemetry.csv"
    telem_f = telem_csv.open("w", encoding="utf-8")
    telem_p = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,utilization.memory,power.draw,memory.used",
         "--format=csv,noheader,nounits", "-l", "1"],
        stdout=telem_f, stderr=subprocess.DEVNULL, text=True,
    )

    t0 = time.perf_counter()
    procs = []
    env = dict(os.environ, W=str(out_dir))
    for wi in range(n_workers):
        wname = f"p0-w{wi}"
        st_dir = out_dir / "state" / wname
        if st_dir.exists():
            shutil.rmtree(st_dir)
        log_f = (logs_dir / f"{wname}.log").open("w", encoding="utf-8")
        cmd = [
            "/usr/bin/python3", "-u", LEASE_PY, wname,
            TORCH_PY, "-u", str(out_dir / "src/worker_p0.py"),
            "--worker-id", wname,
            "--queue", str(queue_path),
            "--pack", args.pack,
            "--preds-dir", args.preds_dir,
            "--out", str(out_dir),
        ]
        p = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((wname, p, log_f))
        time.sleep(0.5)

    failed = []
    for wname, p, log_f in procs:
        rc = p.wait()
        log_f.close()
        txt = (logs_dir / f"{wname}.log").read_text(encoding="utf-8")
        print(f"=== {wname} (rc={rc}) ===", flush=True)
        for line in txt.splitlines()[-10:]:
            print("  " + line, flush=True)
        if rc != 0:
            failed.append((wname, rc))

    telem_p.terminate()
    try:
        telem_p.wait(timeout=3)
    except Exception:
        telem_p.kill()
    telem_f.close()

    cluster_wall_s = round(time.perf_counter() - t0, 2)
    q_final = json.loads(queue_path.read_text(encoding="utf-8"))
    q_final["cluster_wall_s"] = cluster_wall_s
    q_final["failed_workers"] = failed
    queue_path.write_text(json.dumps(q_final, indent=2) + "\n", encoding="utf-8")
    print(f"P0_CLUSTER_DONE wall={cluster_wall_s}s n_workers={n_workers} failed={failed}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
