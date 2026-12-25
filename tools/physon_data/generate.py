import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .kimi_client import KimiClient
from .render import image_data_url, render_sequence
from .sim_backend import MODES, PhysicsParams, ProvisionalAnalyticBackend


FIELDS = "link_mode, stiffness, damping_ratio, rest_gap, gap_offset, relative_velocity, mass_ratio, restitution"


def request_scenarios(client, count, out_dir, max_rounds=3):
    import numpy as np

    per_mode = count // 3
    pools = {m: [] for m in MODES}
    raw_log = out_dir / "llm_scenario_calls.jsonl"

    def add_items(items):
        for item in items:
            try:
                mode = str(item["link_mode"])
                if mode not in MODES or len(pools[mode]) >= per_mode:
                    continue
                p = PhysicsParams(
                    link_mode=mode,
                    stiffness=float(np_clip(item["stiffness"], 2.0, 45.0)),
                    damping_ratio=float(np_clip(item["damping_ratio"], 0.02, 0.35)),
                    rest_gap=float(np_clip(item["rest_gap"], 1.3, 2.3)),
                    gap_offset=float(np_clip(item["gap_offset"], -0.4, 0.7)),
                    relative_velocity=float(np_clip(item["relative_velocity"], -1.2, 1.2)),
                    mass_ratio=float(np_clip(item["mass_ratio"], 0.6, 1.6)),
                    restitution=float(np_clip(item["restitution"], 0.75, 1.0)),
                )
                if p.rest_gap + p.gap_offset >= 0.75:
                    pools[mode].append(p)
            except (KeyError, TypeError, ValueError):
                continue

    start_round = 0
    if raw_log.exists():
        for line in raw_log.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            start_round = max(start_round, int(record["round"]) + 1)
            data = record["result"].get("data", {})
            add_items(data.get("scenarios", []) if isinstance(data, dict) else [])
    for round_idx in range(start_round, max_rounds):
        missing = {m: max(0, per_mode - len(pools[m])) for m in MODES}
        if not any(missing.values()):
            break
        ask = {m: min(12, missing[m]) for m in MODES}
        prompt = (
            "你是物理仿真任务设计师。为一个研究观察者推断隐藏连接的数据集提出参数组合。"
            "系统包含槽位A和B两个物体，它们的内部连接不画在图中。连接类型三种：free（无连接）、spring（弹性连接）、rigid（近似刚性连接）。"
            f"请返回严格JSON对象 {{\"scenarios\":[...]}}，包含 {sum(ask.values())} 个场景，字段仅为 {FIELDS}。"
            f"各模式数量要求：free {ask['free']}、spring {ask['spring']}、rigid {ask['rigid']}。"
            "取值范围：free和rigid的stiffness可填20，spring为2~45 N/m；damping_ratio 0.02~0.35；rest_gap 1.3~2.3 m；"
            "gap_offset -0.4~0.7 m（初距=rest_gap+gap_offset）；relative_velocity -1.2~1.2 m/s；mass_ratio 0.6~1.6；restitution 0.75~1.0。"
            "让间距、相对速度和刚度覆盖有区分度的范围，避免近似重复。只输出JSON，不要解释。"
        )
        result = client.chat_json([{"role": "user", "content": prompt}], max_tokens=10000, reasoning_effort="low")
        items = result["data"].get("scenarios", []) if isinstance(result["data"], dict) else []
        with raw_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"round": round_idx, "result": result}, ensure_ascii=False) + "\n")
        add_items(items)

    rng = np.random.default_rng(90210)
    selected = []
    sources = []
    for mode in MODES:
        base = list(pools[mode][:per_mode])
        sources.extend(["k3.2-flash"] * len(base))
        while len(base) < per_mode:
            base.append(PhysicsParams(
                mode,
                float(rng.uniform(3.0, 42.0)),
                float(rng.uniform(0.03, 0.3)),
                float(rng.uniform(1.4, 2.2)),
                float(rng.uniform(-0.3, 0.6)),
                float(rng.uniform(-1.0, 1.0)),
                float(rng.uniform(0.7, 1.5)),
                float(rng.uniform(0.8, 0.98)),
            ))
            sources.append("program_parameter_expansion")
        selected.extend(base)
    return selected, sources


def np_clip(value, lo, hi):
    return max(lo, min(hi, float(value)))


def annotate_one(client, sample, path, max_attempts=3):
    prompt = (
        "这是一组按时间顺序排列的2行4列画面，每幅上方标有时间，槽位A是蓝色方块，槽位B是红色圆。"
        "两者之间的内部连接故意未画出，可能类型为 free（无内部连接）、spring（弹性连接）、rigid（刚性连接）。"
        "请只根据可见运动估计A/B中心间距（单位m，画面有1m比例尺），并判断连接类型。"
        "输出严格JSON，不要解释，字段：gap_m（按时间顺序的8个正数），mode_hint（free/spring/rigid/unknown），confidence（0到1），evidence（不超过40字）。"
    )
    content = [
        {"type": "image_url", "image_url": {"url": image_data_url(path)}},
        {"type": "text", "text": prompt},
    ]
    last_error = None
    for attempt in range(max_attempts):
        try:
            result = client.chat_json([{"role": "user", "content": content}], max_tokens=3000, reasoning_effort="low")
            data = result["data"]
            gaps = [float(x) for x in data["gap_m"]]
            if len(gaps) != len(sample["frames"]):
                raise ValueError(f"expected 8 gaps, got {len(gaps)}")
            if not all(0.05 <= x <= 30.0 for x in gaps):
                raise ValueError(f"unreasonable gaps: {gaps}")
            hint = str(data.get("mode_hint", "unknown")).lower()
            if hint not in MODES:
                hint = "unknown"
            annotation = {
                "valid": True,
                "gap_m": gaps,
                "mode_hint": hint,
                "confidence": float(np_clip(data.get("confidence", 0.5), 0.0, 1.0)),
                "evidence": str(data.get("evidence", ""))[:200],
                "raw_content": result["raw_content"],
                "usage": result["usage"],
                "model": result["model"],
            }
            return annotation
        except Exception as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    return {"valid": False, "error": str(last_error)}


def generate(out_dir, count=192, workers=4, skip_vlm=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sim_dir = out_dir / "simulations"
    img_dir = out_dir / "observations"
    sim_dir.mkdir(exist_ok=True)
    img_dir.mkdir(exist_ok=True)
    client = KimiClient()
    proposals_path = out_dir / "proposals.json"
    if proposals_path.exists():
        cached = json.loads(proposals_path.read_text(encoding="utf-8"))
        proposals = [PhysicsParams(**item["proposal"]) for item in cached]
        sources = [item["proposal_source"] for item in cached]
    else:
        proposals, sources = request_scenarios(client, count, out_dir)
        proposals_path.write_text(json.dumps([{"proposal": vars(p), "proposal_source": s} for p, s in zip(proposals, sources)], ensure_ascii=False, indent=2), encoding="utf-8")
    fallback = sum(s != "k3.2-flash" for s in sources)
    backend = ProvisionalAnalyticBackend()
    samples = []
    for i, (p, source) in enumerate(zip(proposals, sources)):
        sample_id = f"pilot-{i:04d}"
        sim = backend.simulate(p, seed=731000 + i * 17)
        sim_path = sim_dir / f"{sample_id}.json"
        sim_path.write_text(json.dumps(sim, ensure_ascii=False, indent=2), encoding="utf-8")
        image_path = img_dir / f"{sample_id}.png"
        cv = render_sequence(sim["frames"], image_path)
        samples.append({
            "sample_id": sample_id,
            "proposal_index": i,
            "proposal_source": source,
            "proposal": vars(p),
            "tracking_intention": {"slots": ["A", "B"], "slot_count": 2, "hidden_link": True},
            "link_truth": sim["link_truth"],
            "frames": sim["frames"],
            "simulation_file": str(sim_path.relative_to(out_dir)),
            "image_file": str(image_path.relative_to(out_dir)),
            "cv_observation": cv,
        })
    manifest = {
        "dataset_name": out_dir.name,
        "sim_backend": backend.name,
        "unreal_status": "blocked_local_ue4_4_21_1_custom_plugins_segfault; first batch explicitly provisional_analytic",
        "kimi_model": client.model,
        "kimi_base_url": client.base_url,
        "requested_samples": count,
        "proposal_fallback_count": fallback,
        "created_unix": time.time(),
        "sample_count": len(samples),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    ann_path = out_dir / "annotations.json"
    annotations = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.exists() else {}
    pending = [s for s in samples if not annotations.get(s["sample_id"], {}).get("valid")]
    if not skip_vlm and pending:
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
                    tmp_path = ann_path.with_suffix(".json.tmp")
                    tmp_path.write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8")
                    tmp_path.replace(ann_path)
                    print(f"VLM annotations: {done}/{len(pending)}", flush=True)
    for s in samples:
        s["vlm_observation"] = annotations.get(s["sample_id"], {"valid": False})
        s["link_truth"]["mode_index"] = MODES.index(s["link_truth"]["link_type"])
    (out_dir / "dataset.json").write_text(json.dumps(samples, ensure_ascii=False), encoding="utf-8")
    valid = sum(s["vlm_observation"].get("valid", False) for s in samples)
    summary = {"samples": len(samples), "vlm_valid": valid, "vlm_invalid": len(samples) - valid, "proposal_fallback_count": fallback}
    print(json.dumps(summary, ensure_ascii=False))
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--count", type=int, default=192)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-vlm", action="store_true")
    args = parser.parse_args()
    generate(args.out, args.count, args.workers, args.skip_vlm)
