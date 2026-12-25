"""审计 AMD 场景数据集的隐藏材料场泄漏。

`pd_reference.Peridynamic2D.simulate_batch` 每次调用都用固定随机源
`np.random.default_rng(12345)` 生成逐键刚度/临界伸长随机场，且 `seeds`
参数不参与抽样，因此材料场只取决于场景在批内的位置。配合
`generate_data.py` 的 batch_size=16，场景 i 与 i+16、i+32... 共享同一套
材料场，训练/测试按场景号划分时测试集会复用训练集的材料场。

本脚本只读统计最终时刻新断键集合的两两 IoU（同材料场 vs 异材料场），
用来量化材料场共享对裂纹路径的影响，不写任何文件。

用法: python audit_leakage.py <scene_dir> [batch_size]
"""
import itertools
import sys
from pathlib import Path

import numpy as np


def main(data_dir, batch_size=16, train_limit=64, test_start=80):
    files = sorted(Path(data_dir).glob("scene_*.npz"))
    if not files:
        raise SystemExit(f"no scene_*.npz under {data_dir}")
    scenes = []
    for f in files:
        z = np.load(f)
        scenes.append({
            "id": int(z["scene_id"]),
            "broken": z["broken"][-1] & ~z["init_cut"],
            "nb": len(z["rest"]),
        })
    print("n_scenes", len(scenes), "bonds_per_scene", scenes[0]["nb"], "batch_size", batch_size)

    def iou(a, b):
        union = (a | b).sum()
        return float((a & b).sum() / union) if union else 0.0

    same, diff = [], []
    for i, j in itertools.combinations(range(len(scenes)), 2):
        v = iou(scenes[i]["broken"], scenes[j]["broken"])
        (same if i % batch_size == j % batch_size else diff).append(v)
    same, diff = np.asarray(same), np.asarray(diff)
    print("SAME_PATTERN_PAIRS n=%d mean_iou=%.4f median=%.4f" % (len(same), same.mean(), np.median(same)))
    print("DIFF_PATTERN_PAIRS n=%d mean_iou=%.4f median=%.4f" % (len(diff), diff.mean(), np.median(diff)))
    print("frac of same-pattern pairs above 95th pct of diff-pattern pairs:",
          round(float((same > np.quantile(diff, 0.95)).mean()), 3))

    new_breaks = np.array([int(s["broken"].sum()) for s in scenes])
    print("new_breaks mean/min/max", round(float(new_breaks.mean()), 1), int(new_breaks.min()), int(new_breaks.max()))
    print("train pattern indices", sorted({s["id"] % batch_size for s in scenes if s["id"] < train_limit}))
    print("test pattern indices", sorted({s["id"] % batch_size for s in scenes if s["id"] >= test_start}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
