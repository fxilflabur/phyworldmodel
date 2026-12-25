import json
from pathlib import Path

import numpy as np
import torch

from ..train import fit_model, macro_f1, predict, stratified_split
from .train_variant import named_confusion
from .run_variants import CATEGORIES, ssh_funcs


def build_features(records, categories, cv_map):
    keys = records[0]["feature_keys"]
    sim_x = np.array([[v for k in keys for v in r["sim_metrics"][k]] for r in records], dtype=float)
    vlm_x = []
    for r in records:
        v = r["vlm_observation"]
        vec = []
        for k in keys:
            vals = [float(x) for x in v["metrics"].get(k, [])[:8]]
            vec.extend(vals + [0.0] * (8 - len(vals)))
        vec.extend([1.0 if v["mode_hint"] == c else 0.0 for c in categories])
        vec.append(float(v.get("confidence", 0.5)))
        vlm_x.append(vec)
    cv_x = np.array([cv_map[r["sample_id"]]["features"] for r in records], dtype=float)
    vlm_x = np.array(vlm_x, dtype=float)
    return {
        "cv_image": cv_x,
        "kimi_estimate": vlm_x,
        "cv_plus_kimi": np.concatenate([cv_x, vlm_x], axis=1),
        "sim_geometry": sim_x,
    }


def evaluate(base_dir):
    base_dir = Path(base_dir)
    run_ssh, _, download = ssh_funcs()
    remote_root = "/mnt/sfs_turbo/explorations/projects/unreal/datasets/physon_variants"
    variant_script = Path(__file__).resolve().parent / "cv_features.py"
    upload_path = run_ssh(f"mkdir -p {remote_root}/code", timeout=20, check=False)
    _, upload, _ = ssh_funcs()
    upload(str(variant_script), f"{remote_root}/code")
    summaries = {}
    for kind in ("rope", "cloth", "fluid"):
        root = f"{remote_root}/{kind}"
        print(run_ssh(f"python3 {remote_root}/code/cv_features.py --root {root}", timeout=60, check=False)[1])
        cv_map = json.loads(run_ssh(f"cat {root}/cv_features.json", timeout=30, check=False)[1])
        records = json.loads((base_dir / kind / "dataset.json").read_text(encoding="utf-8"))
        records = [r for r in records if r.get("vlm_observation", {}).get("valid")]
        categories = CATEGORIES[kind]
        labels = np.array([categories.index(r["category"]) for r in records])
        split = stratified_split(labels)
        test = split[2]
        fx = build_features(records, categories, cv_map)
        res = {
            "cv_detection_failures_total": sum(v["detection_failures"] for v in cv_map.values()),
            "test_samples": len(test),
            "classification": {},
        }
        for name, x in fx.items():
            net, scaler, info = fit_model(x, labels, split, "classification")
            pred = predict(net, scaler, x[test]).argmax(axis=1)
            res["classification"][name] = {
                "test_accuracy": float((pred == labels[test]).mean()),
                "test_macro_f1": macro_f1(labels[test], pred),
                "confusion": named_confusion(labels[test], pred, categories),
                **info,
            }
        if kind != "rope":
            yp = np.log(np.array([r["parameter_target"] for r in records], dtype=float))
            res["regression"] = {}
            for name in ("cv_image", "kimi_estimate", "cv_plus_kimi", "sim_geometry"):
                x = fx[name]
                net, scaler, info = fit_model(x, yp, split, "regression")
                pred = np.exp(predict(net, scaler, x[test]).reshape(-1))
                truth = np.exp(yp[test])
                res["regression"][name] = {
                    "mae": float(np.abs(pred - truth).mean()),
                    "r2": float(1 - ((pred - truth) ** 2).sum() / max(((truth - truth.mean()) ** 2).sum(), 1e-12)),
                    **info,
                }
        (base_dir / kind / "training" / "fusion_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        summaries[kind] = res
        print(kind, json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    (base_dir / "fusion_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    return summaries


if __name__ == "__main__":
    import sys
    evaluate(sys.argv[1])
