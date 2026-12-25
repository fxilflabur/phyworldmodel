import argparse
import importlib.util
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ..physon_data.kimi_client import KimiClient
from .prior_compiler import compile_prior_packs


BLENDER_BIN = "/root/p1-ayano-b-1224-2148/blender-4.5.3-linux-x64/blender"
VENV_PY = "/opt/explorations/venv/bin/python"
REMOTE_BASE = "/mnt/sfs_turbo/explorations/projects/world-model/physon_observer"


def ssh_module():
    p = Path(__file__).resolve().parents[3] / "tools" / "ssh_h3.py"
    spec = importlib.util.spec_from_file_location("observer_ssh", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def make_manifest(packs, count=400):
    rng = np.random.default_rng(77123)
    topos = ["grid", "star", "branch", "ring"]
    items = []
    for sid in range(count):
        kinds = list(rng.choice(3, size=2, replace=False)) if sid % 3 else [0, 1, 2]
        prop = {
            "amplitude": float(rng.uniform(0.15, 0.42)),
            "frequency": float(rng.uniform(0.6, 1.4)),
            "second_driver": bool(rng.integers(0, 2)),
            "mass": float(rng.uniform(0.7, 1.4)),
            "restitution": float(rng.uniform(0.3, 0.8)),
            "stiffness": float(rng.uniform(15, 80)),
            "damping": float(rng.uniform(0.5, 3.0)),
            "allowed_kinds": kinds,
        }
        items.append({
            "scene_id": sid,
            "topology": topos[sid % 4],
            "proposal": prop,
            "prior_pack": packs[sid % len(packs)],
        })
    return items


def output_llm_report(metrics, prior_info, out_path):
    compact = {
        "gpu": metrics.get("gpu"),
        "prior_input": prior_info,
        "models": {},
    }
    for name, m in metrics["models"].items():
        compact["models"][name] = {
            "parameters": m["parameters"],
            "train_seconds": m["train_seconds"],
            "eval": {
                split: {
                    prior: {
                        "position_mae_m": v["position_mae_m"],
                        "non_driver_position_mae_m": v["non_driver_position_mae_m"],
                        "tolerance_pass_rate": v["tolerance_pass_rate"],
                        "by_k_mae": {k: kk["position_mae_m"] for k, kk in v["by_k"].items()},
                    }
                    for prior, v in m["eval"][split].items()
                }
                for split in m["eval"]
            },
        }
    prompt = (
        "你是世界模型实验的输出解释器。根据下面的真实训练指标生成中文分析报告，不要改写或编造数字。"
        "必须说明：1) GNN与MLP在test_id、未见观察者尺度test_unseen_scale、未见拓扑test_ood_topology上的差异；"
        "2) P+/P0/P-先验扰动下是否依赖先验；3) 这些结果支持或反对‘Physon尺度由观察者决定’；4) 下一步最重要的两个实验。"
        "报告控制在900字内，只输出严格JSON：{\"summary_zh\":\"...\", \"key_findings\":[\"...\"], \"risks\":[\"...\"], \"next_experiments\":[\"...\"]}。\n"
        + json.dumps(compact, ensure_ascii=False)
    )
    result = KimiClient().chat_json([{"role": "user", "content": prompt}], max_tokens=4000, reasoning_effort="low")
    report = result["data"]
    report["_meta"] = {"model": result["model"], "usage": result["usage"], "raw_content": result["raw_content"], "label_level": "Silver interpretation of real metrics"}
    Path(out_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def run(out_dir, count=400, workers=8, epochs=10):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ssh = ssh_module()
    run_ssh, upload, download = ssh.run, ssh.upload, ssh.download

    prior_path = out_dir / "prior_packs.json"
    packs = compile_prior_packs(prior_path, count=12, nodes=16)
    prior_info = json.loads(prior_path.read_text(encoding="utf-8"))
    manifest = make_manifest(packs, count)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    remote_code = f"{REMOTE_BASE}/code"
    remote_sim = f"{REMOTE_BASE}/sim"
    remote_train = f"{REMOTE_BASE}/training"
    run_ssh(f"mkdir -p {remote_code} {remote_sim} {remote_train}", timeout=30)
    code_dir = Path(__file__).resolve().parent
    for name in ["blender_observer_worker.py", "observer_data.py", "model.py", "train_observer.py"]:
        upload(str(code_dir / name), remote_code)
    upload(str(manifest_path), remote_code)

    def worker(w):
        cpus = f"{64 + w * 4}-{64 + w * 4 + 3}"
        log = f"{REMOTE_BASE}/logs_w_{w}.log"
        cmd = (
            f"mkdir -p {REMOTE_BASE}/logs && "
            f"OMP_NUM_THREADS=4 timeout 1200s taskset -c {cpus} {BLENDER_BIN} -b --factory-startup "
            f"-P {remote_code}/blender_observer_worker.py -- "
            f"--manifest {remote_code}/manifest.json --out {remote_sim} --worker {w} --workers {workers} "
            f"> {log} 2>&1; echo $? > {REMOTE_BASE}/logs/w_{w}.rc; tail -n 3 {log}"
        )
        rc, out, err = run_ssh(cmd, timeout=1300, check=False)
        rc_text = run_ssh(f"cat {REMOTE_BASE}/logs/w_{w}.rc", timeout=20, check=False)[1].strip()
        return w, rc_text, out[-1000:]

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(worker, w) for w in range(workers)]
        for f in as_completed(futs):
            print("WORKER", f.result(), flush=True)
    sim_count = int(run_ssh(f"ls {remote_sim}/*.npz | wc -l", timeout=30)[1].strip())
    print("SIM_NPZ_COUNT", sim_count, flush=True)
    if sim_count < int(count * 0.95):
        raise RuntimeError(f"Too few Blender simulations: {sim_count}")

    data_remote = f"{REMOTE_BASE}/observer_dataset.npz"
    build_cmd = (
        f"{VENV_PY} {remote_code}/observer_data.py {remote_sim} {remote_code}/manifest.json {data_remote} "
        f"> {REMOTE_BASE}/build_dataset.log 2>&1; echo $? > {REMOTE_BASE}/build_dataset.rc; tail -n 10 {REMOTE_BASE}/build_dataset.log"
    )
    print(run_ssh(build_cmd, timeout=900, check=False)[1], flush=True)
    build_rc = run_ssh(f"cat {REMOTE_BASE}/build_dataset.rc", timeout=20)[1].strip()
    if build_rc != "0":
        raise RuntimeError(f"Dataset build failed rc={build_rc}")

    train_cmd = (
        f"cd {remote_code} && CUDA_VISIBLE_DEVICES=0 {VENV_PY} train_observer.py --data {data_remote} "
        f"--out {remote_train} --epochs {epochs} > {REMOTE_BASE}/train.log 2>&1; "
        f"echo $? > {REMOTE_BASE}/train.rc; tail -n 25 {REMOTE_BASE}/train.log"
    )
    print(run_ssh(train_cmd, timeout=1800, check=False)[1], flush=True)
    train_rc = run_ssh(f"cat {REMOTE_BASE}/train.rc", timeout=20)[1].strip()
    if train_rc != "0":
        raise RuntimeError(f"Training failed rc={train_rc}")

    local_metrics = out_dir / "metrics.json"
    download(f"{remote_train}/metrics.json", str(local_metrics))
    metrics = json.loads(local_metrics.read_text(encoding="utf-8"))
    report = output_llm_report(metrics, {"pack_count": len(packs), "fallback_count": prior_info.get("fallback_count", 0), "sources": [p["source"] for p in packs]}, out_dir / "llm_output_report.json")
    summary = {
        "local_out": str(out_dir),
        "remote_root": REMOTE_BASE,
        "wall_seconds": round(time.time() - t0, 1),
        "sim_scenes": sim_count,
        "prior_sources": prior_info.get("packs") and {p["source"] for p in prior_info["packs"]} or [],
        "llm_summary_zh": report.get("summary_zh"),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RUN_COMPLETE", json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--count", type=int, default=400)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--epochs", type=int, default=10)
    a = p.parse_args()
    run(a.out, a.count, a.workers, a.epochs)
