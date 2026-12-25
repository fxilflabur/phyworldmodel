import json
from pathlib import Path

import numpy as np

from ..train import confusion_matrix, fit_model, macro_f1, predict, stratified_split


def named_confusion(y_true, y_pred, categories):
    m = np.zeros((len(categories), len(categories)), dtype=int)
    for a, b in zip(y_true, y_pred):
        if 0 <= int(a) < len(categories) and 0 <= int(b) < len(categories):
            m[int(a), int(b)] += 1
    return {categories[i]: {categories[j]: int(m[i, j]) for j in range(len(categories))} for i in range(len(categories))}


def run(records, categories, out_dir, parameter_name):
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    labels = np.array([categories.index(r["category"]) for r in records])
    split = stratified_split(labels)
    _, _, test = split
    keys = records[0]["feature_keys"]
    sim_x = np.array([[v for k in keys for v in r["sim_metrics"][k]] for r in records], dtype=float)
    vlm_x = []
    raw_hint = []
    for r in records:
        v = r["vlm_observation"]
        vec = []
        for k in keys:
            vals = v["metrics"].get(k, [0] * 8)
            vec.extend([float(x) for x in vals[:8]] + [0.0] * max(0, 8 - len(vals)))
        vec.extend([1.0 if v["mode_hint"] == c else 0.0 for c in categories])
        vec.append(float(v.get("confidence", 0.5)))
        vlm_x.append(vec)
        raw_hint.append(categories.index(v["mode_hint"]) if v["mode_hint"] in categories else -1)
    vlm_x = np.array(vlm_x, dtype=float)
    raw_hint = np.array(raw_hint)

    result = {
        "samples": len(records),
        "split": {"train": len(split[0]), "val": len(split[1]), "test": len(split[2])},
        "zero_shot": {
            "accuracy": float((raw_hint[test] == labels[test]).mean()),
            "macro_f1": macro_f1(labels[test], raw_hint[test]),
        },
        "classification": {},
        "provenance": "Labels and sim_metrics come from Blender solver parameters and simulated geometry; Kimi sees only montage images.",
    }
    for name, x in (("kimi_features", vlm_x), ("sim_geometry_features", sim_x)):
        net, scaler, info = fit_model(x, labels, split, "classification")
        pred = predict(net, scaler, x[test]).argmax(axis=1)
        result["classification"][name] = {
            "test_accuracy": float((pred == labels[test]).mean()),
            "test_macro_f1": macro_f1(labels[test], pred),
            "confusion": named_confusion(labels[test], pred, categories),
            **info,
        }
        torch_save(net, out_dir / f"{name}.pt")

    if parameter_name:
        yp = np.log(np.array([r["parameter_target"] for r in records], dtype=float))
        result["regression"] = {}
        for name, x in (("kimi_features", vlm_x), ("sim_geometry_features", sim_x)):
            net, scaler, info = fit_model(x, yp, split, "regression")
            pred = np.exp(predict(net, scaler, x[test]).reshape(-1))
            truth = np.exp(yp[test])
            result["regression"][name] = {
                "target": parameter_name,
                "test_samples": int(len(test)),
                "mae": float(np.abs(pred - truth).mean()),
                "r2": float(1 - ((pred - truth) ** 2).sum() / max(((truth - truth.mean()) ** 2).sum(), 1e-12)),
                **info,
            }
    (out_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def torch_save(net, path):
    import torch
    torch.save(net.state_dict(), path)
