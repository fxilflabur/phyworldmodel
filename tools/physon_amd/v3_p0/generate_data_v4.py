"""Generate leak-free 1,024-scene data_v4 + 32-pair same-geometry different-material counterfactual panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time

import numpy as np

from pd_reference_v4 import Peridynamic2DV4


def save_scene_npz(path: Path, payload: dict):
    np.savez_compressed(path, **payload)


def generate_v4(out_dir: Path, paired_dir: Path, count: int = 1024, batch_size: int = 64, n_pairs: int = 32):
    out_dir.mkdir(parents=True, exist_ok=True)
    paired_dir.mkdir(parents=True, exist_ok=True)

    sim = Peridynamic2DV4(side=40, device="cuda")
    rng = np.random.default_rng(2026122504)
    t0 = time.perf_counter()

    # Balanced loading modes across splits (train: 0..715, val: 716..869, test: 870..1023)
    modes_all = np.array([i % 4 for i in range(count)], dtype=np.int64)
    # Shuffle within each split so modes are evenly distributed across batch slots too!
    for a, b in ((0, 716), (716, 870), (870, count)):
        rng.shuffle(modes_all[a:b])

    done = 0
    new_break_counts = []
    max_abs_pos = 0.0
    all_finite = True

    with ThreadPoolExecutor(max_workers=12) as io_pool:
        futs = []
        for start in range(0, count, batch_size):
            bs = min(batch_size, count - start)
            sids = np.arange(start, start + bs, dtype=np.int64)
            mat_seeds = 100000 + sids  # Strictly unique material seed per scene!
            lmodes = modes_all[start : start + bs]

            rates = rng.uniform(0.056, 0.082, size=bs).astype(np.float32)
            ramps = rng.uniform(4.2, 6.8, size=bs).astype(np.float32)
            ss = rng.uniform(0.90, 1.10, size=bs).astype(np.float32)
            cs = rng.uniform(0.66, 0.85, size=bs).astype(np.float32)
            nlens = rng.uniform(0.20, 0.40, size=bs).astype(np.float32)

            langles = np.zeros(bs, dtype=np.float32)
            nxs = np.zeros(bs, dtype=np.float32)
            nys = np.zeros(bs, dtype=np.float32)
            nangles = np.zeros(bs, dtype=np.float32)

            for i in range(bs):
                lm = int(lmodes[i])
                if lm == 0:
                    # Uniaxial-X: edge notch from left (+1) or right (-1)
                    nxs[i] = float(rng.choice([-1.0, 1.0]))
                    nys[i] = float(rng.uniform(0.32, 0.68))
                    nangles[i] = float(rng.uniform(-0.35, 0.35))
                elif lm == 1:
                    # Uniaxial-Y: edge notch from bottom (+1) or top (-1)
                    nxs[i] = float(rng.uniform(0.32, 0.68))
                    nys[i] = float(rng.choice([-1.0, 1.0]))
                    nangles[i] = float(rng.uniform(-0.35, 0.35))
                elif lm == 2:
                    # Biaxial-XY: interior angled slit
                    nxs[i] = float(rng.uniform(0.35, 0.65))
                    nys[i] = float(rng.uniform(0.35, 0.65))
                    nangles[i] = float(rng.uniform(-math.pi * 0.5, math.pi * 0.5))
                else:
                    # Oblique rotated uniaxial: notch roughly perpendicular to tension axis
                    th = float(rng.uniform(-0.62, 0.62)) + float(rng.choice([0.0, math.pi * 0.5]))
                    langles[i] = th
                    nxs[i] = float(rng.uniform(0.34, 0.66))
                    nys[i] = float(rng.uniform(0.34, 0.66))
                    nangles[i] = th + math.pi * 0.5 + float(rng.uniform(-0.25, 0.25))

            out = sim.simulate_batch(
                mat_seeds,
                strain_rates=rates,
                load_modes=lmodes,
                load_angles=langles,
                ramp_times=ramps,
                notch_xs=nxs,
                notch_ys=nys,
                notch_lens=nlens,
                notch_angles=nangles,
                stiffness_scales=ss,
                crit_scales=cs,
            )

            all_finite = all_finite and bool(np.isfinite(out["positions"]).all() and np.isfinite(out["damage"]).all())
            max_abs_pos = max(max_abs_pos, float(np.abs(out["positions"]).max()))

            for i in range(bs):
                idx = int(sids[i])
                nb_new = int((out["broken"][i, -1] & ~out["init_cut"][i]).sum())
                new_break_counts.append(nb_new)
                payload = dict(
                    positions=out["positions"][i],
                    broken=out["broken"][i],
                    damage=out["damage"][i],
                    b_stiff=out["b_stiff"][i],
                    b_crit=out["b_crit"][i],
                    src=out["src"],
                    dst=out["dst"],
                    rest=out["rest"],
                    init_cut=out["init_cut"][i],
                    x0=out["x0"],
                    strain_rate=np.float32(rates[i]),
                    load_mode=np.int64(lmodes[i]),
                    load_angle=np.float32(langles[i]),
                    ramp_time=np.float32(ramps[i]),
                    notch_x=np.float32(nxs[i]),
                    notch_y=np.float32(nys[i]),
                    notch_len=np.float32(nlens[i]),
                    notch_angle=np.float32(nangles[i]),
                    stiffness_scale=np.float32(ss[i]),
                    crit_scale=np.float32(cs[i]),
                    scene_id=np.int64(idx),
                    mat_seed=np.int64(mat_seeds[i]),
                )
                futs.append(io_pool.submit(save_scene_npz, out_dir / f"scene_{idx:04d}.npz", payload))
                done += 1
            if done % 256 == 0 or done == count:
                print(f"PD_V4_PROGRESS {done}/{count} elapsed={time.perf_counter() - t0:.1f}s", flush=True)
        for f in futs:
            f.result()

    # Generate 32 paired same-geometry / different-material counterfactual scenes (64 total)
    t_p0 = time.perf_counter()
    p_modes = np.array([i % 4 for i in range(n_pairs)], dtype=np.int64)
    p_rates = rng.uniform(0.060, 0.080, size=n_pairs).astype(np.float32)
    p_ramps = rng.uniform(4.5, 6.5, size=n_pairs).astype(np.float32)
    p_ss = rng.uniform(0.95, 1.05, size=n_pairs).astype(np.float32)
    p_cs = rng.uniform(0.70, 0.82, size=n_pairs).astype(np.float32)
    p_nlens = rng.uniform(0.24, 0.36, size=n_pairs).astype(np.float32)
    p_nxs = np.where(p_modes == 0, 1.0, rng.uniform(0.38, 0.62, size=n_pairs)).astype(np.float32)
    p_nys = np.where(p_modes == 1, 1.0, rng.uniform(0.38, 0.62, size=n_pairs)).astype(np.float32)
    p_langles = np.where(p_modes == 3, rng.uniform(-0.5, 0.5, size=n_pairs), 0.0).astype(np.float32)
    p_nangles = np.where(p_modes == 3, p_langles + math.pi * 0.5, 0.0).astype(np.float32)

    dup = lambda a: np.repeat(a, 2)
    pair_seeds = np.array([900000 + 2 * i + k for i in range(n_pairs) for k in (0, 1)], dtype=np.int64)
    p_out = sim.simulate_batch(
        pair_seeds,
        strain_rates=dup(p_rates),
        load_modes=dup(p_modes),
        load_angles=dup(p_langles),
        ramp_times=dup(p_ramps),
        notch_xs=dup(p_nxs),
        notch_ys=dup(p_nys),
        notch_lens=dup(p_nlens),
        notch_angles=dup(p_nangles),
        stiffness_scales=dup(p_ss),
        crit_scales=dup(p_cs),
    )
    pair_ious = []
    for i in range(n_pairs):
        ba = p_out["broken"][2 * i, -1] & ~p_out["init_cut"][2 * i]
        bb = p_out["broken"][2 * i + 1, -1] & ~p_out["init_cut"][2 * i + 1]
        u = int((ba | bb).sum())
        pair_ious.append(float((ba & bb).sum() / u) if u > 0 else 0.0)
        for k, tag in ((0, "a"), (1, "b")):
            idx = 2 * i + k
            np.savez_compressed(
                paired_dir / f"pair_{i:02d}_{tag}.npz",
                positions=p_out["positions"][idx],
                broken=p_out["broken"][idx],
                damage=p_out["damage"][idx],
                b_stiff=p_out["b_stiff"][idx],
                b_crit=p_out["b_crit"][idx],
                src=p_out["src"],
                dst=p_out["dst"],
                rest=p_out["rest"],
                init_cut=p_out["init_cut"][idx],
                x0=p_out["x0"],
                load_mode=np.int64(p_modes[i]),
                strain_rate=np.float32(p_rates[i]),
                ramp_time=np.float32(p_ramps[i]),
                pair_id=np.int64(i),
                mat_seed=np.int64(pair_seeds[idx]),
            )

    nb_arr = np.asarray(new_break_counts, dtype=np.int64)
    info = dict(
        count=count,
        side=40,
        bonds_per_scene=int(sim.nb),
        splits=dict(train=[0, 715], val=[716, 869], test=[870, count - 1]),
        all_finite=all_finite,
        max_abs_pos=round(max_abs_pos, 3),
        new_breaks_mean=round(float(nb_arr.mean()), 1),
        new_breaks_median=round(float(np.median(nb_arr)), 1),
        new_breaks_min=int(nb_arr.min()),
        new_breaks_max=int(nb_arr.max()),
        frac_scenes_with_breaks=round(float((nb_arr > 0).mean()), 4),
        paired_mat_pairs=n_pairs,
        paired_mat_same_geom_diff_mat_mean_iou=round(float(np.mean(pair_ious)), 4),
        paired_mat_same_geom_diff_mat_median_iou=round(float(np.median(pair_ious)), 4),
        wall_seconds=round(time.perf_counter() - t0, 2),
        paired_wall_seconds=round(time.perf_counter() - t_p0, 2),
    )
    (out_dir / "generation_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("DATA_V4_DONE:", json.dumps(info, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--paired-out", required=True)
    ap.add_argument("--count", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    generate_v4(Path(args.out), Path(args.paired_out), count=args.count, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
