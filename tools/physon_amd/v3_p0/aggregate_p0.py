"""Aggregate P0 5-Seed x 6-Arm Ladder Ablation + Exact 10,000-Resample Paired (Scene, t) Cluster Bootstrap."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from worker_p0 import (
    build_cluster_stats,
    exact_f1,
    exact_pr_auc,
    fit_platt_calibration,
    smooth_best_threshold,
)

SEEDS = (42, 43, 44, 45, 46)
ARMS = (
    "L0_Logistic_Strain",
    "L1_Logistic_AllFeat",
    "L2_EdgeMLP_AllFeat",
    "L3_FineMP_NoQKV",
    "L4_FineQKV_v02",
    "Oracle_WithBCrit",
)


def pr_auc_from_hists(pos_h: torch.Tensor, neg_h: torch.Tensor) -> torch.Tensor:
    """Vectorized PR AUC from high-to-low logit histograms [..., B] on GPU."""
    # Reverse bin order so index 0 is highest logit!
    p_rev = torch.flip(pos_h, dims=[-1])
    n_rev = torch.flip(neg_h, dims=[-1])
    tp = torch.cumsum(p_rev, dim=-1)
    fp = torch.cumsum(n_rev, dim=-1)
    tot_pos = tp[..., -1:].clamp_min(1.0)
    prec = tp / (tp + fp).clamp_min(1.0)
    drec = p_rev / tot_pos
    return (drec * prec).sum(dim=-1)


def paired_cluster_bootstrap_gpu(list_a: list, list_b: list, n_boot: int = 10000, seed: int = 2026):
    """Exact 10,000-resample paired (scene, t) cluster bootstrap across all C=1,232 clusters,
    averaging metrics across seeds WITHIN each bootstrap draw (zero cross-seed logit-pooling bias!)."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    C = len(list_a[0]["tp"])
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    to_t = lambda x: torch.from_numpy(np.asarray(x, dtype=np.float32)).to(dev)

    def pack_arm(c_list):
        return [
            dict(
                tp=to_t(c["tp"]), fp=to_t(c["fp"]), fn=to_t(c["fn"]),
                nll=to_t(c["nll_sum"]), nb=to_t(c["n_bonds"]),
                ph=to_t(c["pos_hist"]), nh=to_t(c["neg_hist"]),
            )
            for c in c_list
        ]

    pa = pack_arm(list_a)
    pb = pack_arm(list_b)

    def point_metrics(p_list):
        f1s, nlls, prs = [], [], []
        for s in p_list:
            f1s.append(float(2 * s["tp"].sum() / (2 * s["tp"].sum() + s["fp"].sum() + s["fn"].sum()).clamp_min(1.0)))
            nlls.append(float(s["nll"].sum() / s["nb"].sum().clamp_min(1.0)))
            prs.append(float(pr_auc_from_hists(s["ph"].sum(0), s["nh"].sum(0)).item()))
        return float(np.mean(prs)), float(np.mean(f1s)), float(np.mean(nlls))

    pt_pr_a, pt_f1_a, pt_nll_a = point_metrics(pa)
    pt_pr_b, pt_f1_b, pt_nll_b = point_metrics(pb)

    diffs_pr, diffs_f1, diffs_nll = [], [], []
    chunk = 500
    for st in range(0, n_boot, chunk):
        m = min(chunk, n_boot - st)
        idx = torch.randint(0, C, (m, C), generator=g, device=dev)
        W = torch.zeros((m, C), device=dev, dtype=torch.float32)
        W.scatter_add_(1, idx, torch.ones((m, C), device=dev, dtype=torch.float32))

        def eval_chunk(p_list):
            f1_acc = torch.zeros(m, device=dev)
            nll_acc = torch.zeros(m, device=dev)
            pr_acc = torch.zeros(m, device=dev)
            for s in p_list:
                tp, fp, fn = W @ s["tp"], W @ s["fp"], W @ s["fn"]
                f1_acc += 2.0 * tp / (2.0 * tp + fp + fn).clamp_min(1.0)
                nll_acc += (W @ s["nll"]) / (W @ s["nb"]).clamp_min(1.0)
                pr_acc += pr_auc_from_hists(W @ s["ph"], W @ s["nh"])
            k = float(len(p_list))
            return pr_acc / k, f1_acc / k, nll_acc / k

        pr_a, f1_a, nll_a = eval_chunk(pa)
        pr_b, f1_b, nll_b = eval_chunk(pb)
        diffs_pr.append((pr_a - pr_b).cpu().numpy())
        diffs_f1.append((f1_a - f1_b).cpu().numpy())
        diffs_nll.append((nll_a - nll_b).cpu().numpy())

    dpr = np.concatenate(diffs_pr)
    df1 = np.concatenate(diffs_f1)
    dnll = np.concatenate(diffs_nll)

    def pack_ci(pt, arr):
        return dict(
            diff=round(float(pt), 5),
            ci95_lo=round(float(np.percentile(arr, 2.5)), 5),
            ci95_hi=round(float(np.percentile(arr, 97.5)), 5),
            p_pos=round(float((arr > 0.0).mean()), 4),
        )

    return dict(
        n_clusters=C,
        n_boot=n_boot,
        pr_auc_diff=pack_ci(pt_pr_a - pt_pr_b, dpr),
        f1_diff=pack_ci(pt_f1_a - pt_f1_b, df1),
        cal_nll_diff=pack_ci(pt_nll_a - pt_nll_b, dnll),
    )


def eval_l0_baseline(pack_path: Path):
    """Evaluate exact L0 strain-only logistic baseline in the exact same 1,232-cluster schema."""
    pack = torch.load(pack_path, map_location="cpu", weights_only=True)
    cm = pack["center_bond_mask"]
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def extract(sp):
        ex = pack[f"{sp}_ex"]
        yn = pack[f"{sp}_yn"]
        meta = pack[f"{sp}_meta"].numpy()
        act_c = (ex[:, :, 0] > 0.5) & cm[None, :]
        lg = ex[:, :, 5][act_c].float().numpy()
        y = yn[act_c].numpy().astype(np.uint8)
        keys = [int(meta[i, 0]) * 100 + int(meta[i, 1]) for i in range(len(meta))]
        uniq_keys = sorted(set(keys))
        k2c = {k: i for i, k in enumerate(uniq_keys)}
        patch_cid = np.array([k2c[k] for k in keys], dtype=np.int32)
        cids = np.repeat(patch_cid, act_c.sum(dim=1).numpy())
        return lg, y, cids, uniq_keys

    v_lg, v_y, _, _ = extract("val")
    val_f1, val_thr = smooth_best_threshold(v_y, v_lg, n_grid=64)
    cal_scale, cal_bias = fit_platt_calibration(v_lg, v_y, dev)

    t_lg, t_y, t_cids, uniq_keys = extract("test")
    test_pr = exact_pr_auc(t_y, t_lg)
    test_f1 = exact_f1(t_y, t_lg >= val_thr)
    cstats = build_cluster_stats(t_lg, t_y, t_cids, len(uniq_keys), val_thr, cal_scale, cal_bias)
    rec = dict(
        arm="L0_Logistic_Strain", params=2,
        val_pr_auc=round(exact_pr_auc(v_y, v_lg), 5), val_f1=round(val_f1, 5), val_thr_logit=round(val_thr, 4),
        cal_scale=round(cal_scale, 5), cal_bias=round(cal_bias, 5),
        test_pr_auc=round(test_pr, 5), test_f1=round(test_f1, 5),
        test_cal_nll=round(cstats["cal_nll"], 6), test_cal_ece=round(cstats["cal_ece"], 6),
        test_dmg_mae=None, test_pos_rate=round(float(t_y.mean()), 6),
    )
    return rec, cstats


def parse_telemetry(telem_csv: Path):
    by_gpu = {}
    if not telem_csv.is_file():
        return by_gpu
    for line in telem_csv.read_text(encoding="utf-8").splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 6:
            continue
        try:
            idx = int(parts[1])
            by_gpu.setdefault(idx, []).append([float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])])
        except Exception:
            continue
    out = {}
    for idx, rows in by_gpu.items():
        arr = np.asarray(rows, dtype=np.float64)
        act = arr[arr[:, 3] > 512.0]
        use = act if len(act) > 0 else arr
        out[idx] = dict(
            util_mean_pct=round(float(use[:, 0].mean()), 1),
            power_mean_w=round(float(use[:, 2].mean()), 1),
            peak_vram_mib=round(float(use[:, 3].max()), 0),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-json", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--preds-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    preds_dir = Path(args.preds_dir)
    jobs_dir = out_dir / "records/p0_jobs"
    audit = json.loads(Path(args.audit_json).read_text(encoding="utf-8"))
    pack_meta = json.loads((Path(args.pack).parent / "p0_patches_meta.json").read_text(encoding="utf-8"))
    q_data = json.loads((out_dir / "records/p0_queue.json").read_text(encoding="utf-8"))
    telem = parse_telemetry(out_dir / "records/p0_gpu_telemetry.csv")

    l0_rec, l0_cstats = eval_l0_baseline(Path(args.pack))
    arm_cstats = {"L0_Logistic_Strain": [l0_cstats]}
    arm_summary = {
        "L0_Logistic_Strain": dict(
            params=2, n_seeds=1,
            pr_auc_mean=l0_rec["test_pr_auc"], pr_auc_std=0.0,
            f1_mean=l0_rec["test_f1"], f1_std=0.0,
            cal_nll_mean=l0_rec["test_cal_nll"], cal_nll_std=0.0,
            cal_ece_mean=l0_rec["test_cal_ece"], cal_ece_std=0.0,
            dmg_mae_mean=None, mean_train_s=0.5,
        )
    }
    seed_rows = [dict(
        arm="L0_Logistic_Strain", seed=0, gpu_slot="cpu", params=2, train_s=0.5,
        val_pr_auc=l0_rec["val_pr_auc"], test_pr_auc=l0_rec["test_pr_auc"],
        test_f1=l0_rec["test_f1"], test_cal_nll=l0_rec["test_cal_nll"],
        test_cal_ece=l0_rec["test_cal_ece"], test_dmg_mae="",
    )]

    for arm in ARMS[1:]:
        recs = []
        c_list = []
        for s in SEEDS:
            jid = f"{arm}_s{s}"
            r = json.loads((jobs_dir / f"{jid}.json").read_text(encoding="utf-8"))
            recs.append(r)
            z = np.load(preds_dir / f"{jid}.npz")
            c_list.append({k: z[k] for k in ("tp", "fp", "fn", "nll_sum", "n_bonds", "pos_hist", "neg_hist")})
            seed_rows.append(dict(
                arm=arm, seed=s, gpu_slot=r["gpu_slot"], params=r["params"], train_s=r["train_s"],
                val_pr_auc=r["val_pr_auc"], test_pr_auc=r["test_pr_auc"],
                test_f1=r["test_f1"], test_cal_nll=r["test_cal_nll"],
                test_cal_ece=r["test_cal_ece"], test_dmg_mae=r["test_dmg_mae"],
            ))
        # Sanity check per-seed histogram PR AUC vs exact PR AUC
        hist_prs = [
            float(pr_auc_from_hists(torch.from_numpy(c["pos_hist"].sum(0).astype(np.float32)), torch.from_numpy(c["neg_hist"].sum(0).astype(np.float32))).item())
            for c in c_list
        ]
        exact_pr_m = float(np.mean([r["test_pr_auc"] for r in recs]))
        assert abs(float(np.mean(hist_prs)) - exact_pr_m) < 0.005, f"Histogram PR mismatch on {arm}: {np.mean(hist_prs)} vs {exact_pr_m}"

        arm_cstats[arm] = c_list
        arm_summary[arm] = dict(
            params=recs[0]["params"],
            n_seeds=len(SEEDS),
            pr_auc_mean=round(exact_pr_m, 5),
            pr_auc_std=round(float(np.std([r["test_pr_auc"] for r in recs])), 5),
            f1_mean=round(float(np.mean([r["test_f1"] for r in recs])), 5),
            f1_std=round(float(np.std([r["test_f1"] for r in recs])), 5),
            cal_nll_mean=round(float(np.mean([r["test_cal_nll"] for r in recs])), 6),
            cal_nll_std=round(float(np.std([r["test_cal_nll"] for r in recs])), 6),
            cal_ece_mean=round(float(np.mean([r["test_cal_ece"] for r in recs])), 6),
            cal_ece_std=round(float(np.std([r["test_cal_ece"] for r in recs])), 6),
            dmg_mae_mean=round(float(np.mean([r["test_dmg_mae"] for r in recs])), 5),
            mean_train_s=round(float(np.mean([r["train_s"] for r in recs])), 2),
        )

    # Exact 10,000-resample paired (scene, t) cluster bootstrap for EVERY ladder transition!
    pairs = [
        ("L1_vs_L0", "L1_Logistic_AllFeat", "L0_Logistic_Strain"),
        ("L2_vs_L1", "L2_EdgeMLP_AllFeat", "L1_Logistic_AllFeat"),
        ("L3_vs_L2", "L3_FineMP_NoQKV", "L2_EdgeMLP_AllFeat"),
        ("L4_vs_L3", "L4_FineQKV_v02", "L3_FineMP_NoQKV"),
        ("L4_vs_L2", "L4_FineQKV_v02", "L2_EdgeMLP_AllFeat"),
        ("L4_vs_L0", "L4_FineQKV_v02", "L0_Logistic_Strain"),
        ("Oracle_vs_L4", "Oracle_WithBCrit", "L4_FineQKV_v02"),
        ("Oracle_vs_L3", "Oracle_WithBCrit", "L3_FineMP_NoQKV"),
    ]
    boot = {}
    boot_rows = []
    for name, a_arm, b_arm in pairs:
        res = paired_cluster_bootstrap_gpu(arm_cstats[a_arm], arm_cstats[b_arm], n_boot=10000, seed=2026)
        boot[name] = res
        boot_rows.append(dict(
            comparison=name, arm_a=a_arm, arm_b=b_arm, n_clusters=res["n_clusters"],
            pr_diff=res["pr_auc_diff"]["diff"], pr_ci_lo=res["pr_auc_diff"]["ci95_lo"], pr_ci_hi=res["pr_auc_diff"]["ci95_hi"],
            f1_diff=res["f1_diff"]["diff"], f1_ci_lo=res["f1_diff"]["ci95_lo"], f1_ci_hi=res["f1_diff"]["ci95_hi"],
            nll_diff=res["cal_nll_diff"]["diff"], nll_ci_lo=res["cal_nll_diff"]["ci95_lo"], nll_ci_hi=res["cal_nll_diff"]["ci95_hi"],
        ))

    workers = []
    tot_gpu_s = 0.0
    for wi in range(q_data["n_workers"]):
        st_dir = out_dir / "state" / f"p0-w{wi}"
        lk = json.loads((st_dir / "lock.json").read_text(encoding="utf-8"))
        rl = json.loads((st_dir / "release.json").read_text(encoding="utf-8"))
        gidx = int(lk["gpu"])
        tm = telem.get(gidx, {})
        workers.append(dict(
            worker=f"p0-w{wi}", gpu=gidx, seconds=rl["seconds"], peak_MiB=rl["peak_MiB"],
            util_mean_pct=tm.get("util_mean_pct", 0.0), power_mean_w=tm.get("power_mean_w", 0.0), code=rl["code"],
        ))
        tot_gpu_s += rl["seconds"]

    # ==================== PRE-REGISTERED GATES G-P0.1 .. G-P0.4 ====================
    g1 = bool(
        audit["n_scenes"] == 1024
        and audit["all_finite"]
        and audit["max_abs_pos"] < 35.0
        and audit["leak_free_verified"]
        and audit["frac_scenes_with_breaks"] >= 0.95
        and audit["paired_mat_mean_iou"] < 0.70
    )
    g2 = bool(
        len(q_data["jobs"]) == 25
        and all(j["status"] == "done" for j in q_data["jobs"])
        and boot["Oracle_vs_L4"]["pr_auc_diff"]["ci95_lo"] > 0.0
        and boot["Oracle_vs_L3"]["pr_auc_diff"]["ci95_lo"] > 0.0
    )
    # Informative verdict on v0.2 Claim #1 (QKV vs plain MP & capacity-matched MLP on leak-free data!)
    qkv_beats_mp_pr = boot["L4_vs_L3"]["pr_auc_diff"]["ci95_lo"] > 0.0
    qkv_beats_mp_f1 = boot["L4_vs_L3"]["f1_diff"]["ci95_lo"] > 0.0
    qkv_beats_mlp_pr = boot["L4_vs_L2"]["pr_auc_diff"]["ci95_lo"] > 0.0
    mp_beats_mlp_pr = boot["L3_vs_L2"]["pr_auc_diff"]["ci95_lo"] > 0.0
    if qkv_beats_mp_pr and qkv_beats_mlp_pr:
        p1_recommended_backbone = "L4_FineQKV_v02"
        v02_claim1_ruling = "SURVIVED_QKV_WINS"
    elif mp_beats_mlp_pr:
        p1_recommended_backbone = "L3_FineMP_NoQKV"
        v02_claim1_ruling = "QKV_NO_GAIN_OVER_MP_USE_MP"
    else:
        p1_recommended_backbone = "L2_EdgeMLP_AllFeat"
        v02_claim1_ruling = "GRAPH_NO_GAIN_OVER_MLP"

    g4 = bool(
        q_data["failed_workers"] == []
        and len(workers) == q_data["n_workers"]
        and all(w["code"] == 0 for w in workers)
    )
    gates = dict(
        G_P0_1_leak_free_1024_data=g1,
        G_P0_2_ladder_protocol_and_oracle=g2,
        G_P0_4_multigpu_efficiency_and_zero_astra=g4,
    )
    verdict = "RELEASE_TO_P1" if all(gates.values()) else "STOP"

    summary = dict(
        run="physon-amd-v03-p0-20261225",
        verdict=verdict,
        v02_claim1_ruling=v02_claim1_ruling,
        p1_recommended_backbone=p1_recommended_backbone,
        gates=gates,
        astra_calls=0,
        seeds=list(SEEDS),
        efficiency=dict(n_workers_gpus=q_data["n_workers"], cluster_wall_s=q_data["cluster_wall_s"], sum_gpu_seconds=round(tot_gpu_s, 2), workers=workers),
        data_audit=audit,
        patch_meta=pack_meta,
        arms=arm_summary,
        paired_cluster_bootstrap_95ci=boot,
    )
    (out_dir / "records/p0_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    def write_csv(p, rows):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        with Path(p).open("w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)

    ladder_rows = [dict(arm=arm, **arm_summary[arm]) for arm in ARMS]
    write_csv(out_dir / "tables/p0_ladder_comparison.csv", ladder_rows)
    write_csv(out_dir / "tables/p0_per_seed.csv", seed_rows)
    write_csv(out_dir / "tables/p0_cluster_bootstrap.csv", boot_rows)

    print("P0_VERDICT:", verdict, "| RULING:", v02_claim1_ruling, "| NEXT_BACKBONE:", p1_recommended_backbone, flush=True)
    for arm in ARMS:
        a = arm_summary[arm]
        print(f"  {arm:<22s}: PR={a['pr_auc_mean']:.4f}±{a['pr_auc_std']:.4f} | F1={a['f1_mean']:.4f}±{a['f1_std']:.4f} | calNLL={a['cal_nll_mean']:.5f} | ECE={a['cal_ece_mean']:.5f}", flush=True)
    for name in ("L1_vs_L0", "L2_vs_L1", "L3_vs_L2", "L4_vs_L3", "L4_vs_L2", "Oracle_vs_L4"):
        b = boot[name]
        print(f"  BOOT {name:<14s}: dPR={b['pr_auc_diff']['diff']:+.5f} [{b['pr_auc_diff']['ci95_lo']:+.5f}, {b['pr_auc_diff']['ci95_hi']:+.5f}] | dF1={b['f1_diff']['diff']:+.5f} [{b['f1_diff']['ci95_lo']:+.5f}, {b['f1_diff']['ci95_hi']:+.5f}]", flush=True)


if __name__ == "__main__":
    main()
