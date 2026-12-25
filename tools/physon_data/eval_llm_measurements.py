import argparse
import json
from pathlib import Path

from .kimi_client import KimiClient
from .sim_backend import MODES
from .train import confusion_matrix, macro_f1, stratified_split
import numpy as np


def evaluate(dataset_path, out_dir):
    dataset_path = Path(dataset_path)
    out_dir = Path(out_dir)
    samples = json.loads(dataset_path.read_text(encoding="utf-8"))
    labels = np.array([s["link_truth"]["mode_index"] for s in samples])
    split = stratified_split(labels)
    test = split[2]
    client = KimiClient()
    predictions = {}
    usage_total = 0
    batches = [test[i:i + 12] for i in range(0, len(test), 12)]
    for batch in batches:
        items = []
        for idx in batch:
            s = samples[idx]
            items.append({
                "id": s["sample_id"],
                "times_s": [round(f["time_s"], 3) for f in s["frames"]],
                "measured_gaps_m": [round(g, 3) for g in s["cv_observation"]["cv_gaps_m"]],
            })
        prompt = (
            "以下每组数据是两个物体A和B在不同时间的中心间距测量。它们之间的内部连接未直接给出，候选为："
            "free（无内部连接，间距变化主要由惯性/外部碰撞决定）、spring（弹性连接，相对运动应表现出约束和回复）、rigid（刚性或近似刚性，间距接近固定）。"
            "请逐组判断最可能的link_type，不允许直接给全相同答案，按动力学证据判断。只输出JSON对象 "
            "{\"predictions\":[{\"id\":\"...\",\"mode\":\"free|spring|rigid\",\"confidence\":0到1}]}。\n"
            + json.dumps(items, ensure_ascii=False)
        )
        result = client.chat_json([{"role": "user", "content": prompt}], max_tokens=5000, reasoning_effort="low")
        usage_total += int((result.get("usage") or {}).get("total_tokens", 0))
        for p in result["data"].get("predictions", []):
            if p.get("mode") in MODES:
                predictions[str(p["id"])] = {"mode": p["mode"], "confidence": float(p.get("confidence", 0.5)), "raw": result["raw_content"]}
    y_pred = []
    valid_ids = []
    for idx in test:
        s = samples[idx]
        if s["sample_id"] in predictions:
            valid_ids.append(idx)
            y_pred.append(MODES.index(predictions[s["sample_id"]]["mode"]))
    y_pred = np.array(y_pred)
    y_true = labels[valid_ids]
    result = {
        "test_samples_total": len(test),
        "valid_predictions": len(valid_ids),
        "accuracy": float((y_true == y_pred).mean()) if len(y_pred) else 0.0,
        "macro_f1": macro_f1(y_true, y_pred),
        "confusion": confusion_matrix(y_true, y_pred),
        "usage_total_tokens": usage_total,
        "predictions": {samples[i]["sample_id"]: predictions[samples[i]["sample_id"]]["mode"] for i in valid_ids},
        "note": "Kimi text model receives only program-measured CV gaps and times, never images or link_truth.",
    }
    (out_dir / "text_llm_measurement_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    evaluate(args.dataset, args.out)
