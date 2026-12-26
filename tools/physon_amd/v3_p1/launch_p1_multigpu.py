"""8-GPU Longest-Job-First Dynamic Coordinator for Physon-AMD v0.3 P1 (55 Jobs: 30 P1-A + 25 P1-B)."""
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
    jobs = []
    # Longest-Job-First: P1-A Dual QKV -> Dual MP -> L2 MLP -> P1-B AR -> P1-B NAR
    for track, arm, est in (
        ("p1a", "P1_Oracle_DualQKV", 75),
        ("p1a", "P1_Dual_QKV", 75),
        ("p1a", "P1_Dual_QKV_NoD4", 70),
        ("p1a", "P1_Dual_MP", 65),
        ("p1a", "P1_L2_PhysFeat", 55),
        ("p1a", "P1_L2_BaseRef", 50),
        ("p1b", "E2_Clock_HardAR", 20),
        ("p1b", "E1_Clock_SoftAR", 20),
        ("p1b", "E0_v02_SoftAR_NoClock", 18),
        ("p1b", "E3_Clock_BlockNAR", 10),
        ("p1b", "E4_Clock_FullNAR", 6),
    ):
        for s in SEEDS:
            jobs.append(dict(id=f"{arm}_s{s}", track=track, arm=arm, seed=s, est_s=est, status="pending"))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-gpus", type=int, default=8)
    ap.add_argument("--fine-pack", required=True)
    ap.add_argument("--paired-pack", required=True)
    ap.add_argument("--ev-pack", required=True)
    ap.add_argument("--preds-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reuse-p1b", action="store_true", help="Keep already-completed P1-B jobs done and rerun P1-A only")
    args = ap.parse_args()

    out_dir = Path(args.out)
    queue_path = out_dir / "records/p1_queue.json"
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "records/p1_jobs").mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    free_gpus = count_free_gpus()
    n_workers = min(args.max_gpus, len(free_gpus), 8)
    if n_workers < 1:
        raise RuntimeError(f"No free GPUs available (detected: {free_gpus})")

    jobs = build_ljf_queue()
    if args.reuse_p1b and queue_path.is_file():
        old_q = json.loads(queue_path.read_text(encoding="utf-8"))
        old_map = {j["id"]: j for j in old_q.get("jobs", [])}
        for idx, j in enumerate(jobs):
            if j["track"] == "p1b" and j["id"] in old_map and old_map[j["id"]].get("status") == "done":
                jobs[idx] = old_map[j["id"]]
    n_pending = sum(1 for j in jobs if j["status"] == "pending")
    queue_path.write_text(
        json.dumps(dict(created_at=time.time(), free_gpus_at_start=free_gpus, n_workers=n_workers, jobs=jobs), indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"LAUNCHING {n_workers} dynamic workers across free GPUs {free_gpus} for {n_pending}/{len(jobs)} pending P1 jobs", flush=True)

    telem_csv = out_dir / "records/p1_gpu_telemetry.csv"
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
        wname = f"p1-w{wi}"
        st_dir = out_dir / "state" / wname
        if st_dir.exists():
            shutil.rmtree(st_dir)
        log_f = (logs_dir / f"{wname}.log").open("w", encoding="utf-8")
        cmd = [
            "/usr/bin/python3", "-u", LEASE_PY, wname,
            TORCH_PY, "-u", str(out_dir / "src/worker_p1.py"),
            "--worker-id", wname,
            "--queue", str(queue_path),
            "--fine-pack", args.fine_pack,
            "--paired-pack", args.paired_pack,
            "--ev-pack", args.ev_pack,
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
    print(f"P1_CLUSTER_DONE wall={cluster_wall_s}s n_workers={n_workers} failed={failed}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
