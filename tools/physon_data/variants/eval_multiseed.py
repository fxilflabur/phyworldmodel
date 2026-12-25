import json
import sys
from pathlib import Path

import numpy as np

from ..train import fit_model, predict, stratified_split
from .eval_fusion import build_features
from .run_variants import CATEGORIES, ssh_funcs


def run(base_dir, n_seeds=5):
    base_dir = Path(base_dir)
    run_ssh, _, _ = ssh_funcs()
    remote_root = "/mnt/sfs_turbo/explorations/projects/unreal/datasets/physon_variants"
    out = {}
    for kind in ("rope", "cloth", "fluid"):
        records = json.loads((base_dir / kind / "dataset.json").read_text(encoding="utf-8"))
        records = [r for r in records if r.get("vlm_observation", {}).get("valid")]
        cv_map = json.loads(run_ssh(f"cat {remote_root}/{kind}/cv_features.json", timeout=30, check=False)[1])
        categories = CATEGORIES[kind]
        labels = np.array([categories.index(r["category"]) for r in records])
        fx = build_features(records, categories, cv_map)
        acc = {k: [] for k in fx}
        r2s = {k: [] for k in fx}
        yp = np.log(np.array([r["parameter_target"] for r in records], dtype=float)) if kind != "rope" else None
        for seed in range(100, 100 + n_seeds):
            split = stratified_split(labels, seed=seed)
            test = split[2]
            for name, x in fx.items():
                net, scaler, _ = fit_model(x, labels, split, "classification", seed=seed)
                pred = predict(net, scaler, x[test]).argmax(axis=1)
                acc[name].append(float((pred == labels[test]).mean()))
                if yp is not None:
                    net, scaler, _ = fit_model(x, yp, split, "regression", seed=seed)
                    rp = np.exp(predict(net, scaler, x[test]).reshape(-1))
                    truth = np.exp(yp[test])
                    r2s[name].append(float(1 - ((rp - truth) ** 2).sum() / max(((truth - truth.mean()) ** 2).sum(), 1e-12)))
        out[kind] = {
            "seeds": list(range(100, 100 + n_seeds)),
            "classification_accuracy_mean": {k: float(np.mean(v)) for k, v in acc.items()},
            "classification_accuracy_std": {k: float(np.std(v)) for k, v in acc.items()},
        }
        if yp is not None:
            out[kind]["regression_r2_mean"] = {k: float(np.mean(v)) for k, v in r2s.items()}
            out[kind]["regression_r2_std"] = {k: float(np.std(v)) for k, v in r2s.items()}
    (base_dir / "fusion_multiseed.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    return out


if __name__ == "__main__":
    run(sys.argv[1])
