"""Exact vectorized zero-leakage audit for data_v4 (1,024 scenes) + direct b_crit correlation audit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np


def _load_one(p: Path):
    z = np.load(p)
    sid = int(z["scene_id"])
    brk = (z["broken"][-1] & ~z["init_cut"]).astype(np.float32)
    bcrit = z["b_crit"].astype(np.float32)
    bstiff = z["b_stiff"].astype(np.float32)
    pos_max = float(np.abs(z["positions"]).max())
    fin = bool(np.isfinite(z["positions"]).all() and np.isfinite(bcrit).all() and np.isfinite(bstiff).all())
    return sid, brk, bcrit, pos_max, fin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    data_dir = Path(args.data_dir)
    files = sorted(data_dir.glob("scene_*.npz"))
    assert len(files) >= 512, f"Expected >= 512 scenes, got {len(files)}"

    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(_load_one, files))
    rows.sort(key=lambda r: r[0])

    N = len(rows)
    sids = np.array([r[0] for r in rows], dtype=np.int64)
    B_mat = np.stack([r[1] for r in rows], axis=0)      # [N, nb]
    C_mat = np.stack([r[2] for r in rows], axis=0)      # [N, nb]
    max_pos = max(r[3] for r in rows)
    all_fin = all(r[4] for r in rows)
    counts = B_mat.sum(axis=1)

    # Exact all-pairs crack IoU matrix via matrix multiplication (< 0.5s for 1024x1024!)
    inter = B_mat @ B_mat.T
    union = counts[:, None] + counts[None, :] - inter
    iou_mat = np.where(union > 0, inter / np.maximum(union, 1.0), 0.0)

    # Exact all-pairs per-bond b_crit Pearson correlation matrix
    C_cent = C_mat - C_mat.mean(axis=1, keepdims=True)
    C_norm = C_cent / np.maximum(np.linalg.norm(C_cent, axis=1, keepdims=True), 1e-8)
    corr_mat = C_norm @ C_norm.T

    iu, ju = np.triu_indices(N, k=1)
    iou_u = iou_mat[iu, ju]
    corr_u = corr_mat[iu, ju]

    by_bs = {}
    for bs in (16, 32, 64):
        same = (iu % bs) == (ju % bs)
        diff = ~same
        s_iou, d_iou = iou_u[same], iou_u[diff]
        s_cor, d_cor = corr_u[same], corr_u[diff]
        p95_d = float(np.quantile(d_iou, 0.95))
        ratio = float(s_iou.mean() / max(d_iou.mean(), 1e-8))
        by_bs[f"bs_{bs}"] = dict(
            n_same=int(same.sum()),
            n_diff=int(diff.sum()),
            same_mean_iou=round(float(s_iou.mean()), 5),
            same_median_iou=round(float(np.median(s_iou)), 5),
            diff_mean_iou=round(float(d_iou.mean()), 5),
            diff_median_iou=round(float(np.median(d_iou)), 5),
            iou_ratio_same_over_diff=round(ratio, 4),
            frac_same_above_diff_p95=round(float((s_iou > p95_d).mean()), 4),
            same_bcrit_mean_corr=round(float(s_cor.mean()), 6),
            same_bcrit_max_abs_corr=round(float(np.abs(s_cor).max()), 5),
            diff_bcrit_mean_corr=round(float(d_cor.mean()), 6),
        )

    gen_info = json.loads((data_dir / "generation_info.json").read_text(encoding="utf-8"))
    leak_free = all(
        0.90 <= v["iou_ratio_same_over_diff"] <= 1.10 and abs(v["same_bcrit_mean_corr"]) < 0.01
        for v in by_bs.values()
    )
    audit = dict(
        n_scenes=N,
        bonds_per_scene=int(B_mat.shape[1]),
        all_finite=all_fin,
        max_abs_pos=round(max_pos, 3),
        new_breaks_mean=round(float(counts.mean()), 1),
        new_breaks_min=int(counts.min()),
        new_breaks_max=int(counts.max()),
        frac_scenes_with_breaks=round(float((counts > 0).mean()), 4),
        paired_mat_mean_iou=gen_info["paired_mat_same_geom_diff_mat_mean_iou"],
        paired_mat_median_iou=gen_info["paired_mat_same_geom_diff_mat_median_iou"],
        leak_free_verified=bool(leak_free),
        by_batch_size=by_bs,
        wall_s=round(time.perf_counter() - t0, 2),
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("P0_LEAKAGE_AUDIT:", json.dumps(audit, indent=2), flush=True)
    assert leak_free, "LEAKAGE AUDIT FAILED!"


if __name__ == "__main__":
    main()
