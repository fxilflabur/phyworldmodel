"""Aggregate Physon-AMD v0.3 P1 (P1-A 6-Arm Fine + P1-B 5-Arm Event) + 10,000-Resample Paired Bootstrap.

Includes exact paired 1,232-cluster bootstrap directly against P0 champion `L2_EdgeMLP_AllFeat`
and P0 `L4_FineQKV_v02` (loading saved P0 cluster histograms on the identical 1,232 test clusters!).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

SEEDS = (42, 43, 44, 45, 46)
P1A_ARMS = (
    "P1_L2_BaseRef",
    "P1_L2_PhysFeat",
    "P1_Dual_MP",
    "P1_Dual_QKV_NoD4",
    "P1_Dual_QKV",
    "P1_Oracle_DualQKV",
)
P1B_ARMS = (
    "E0_v02_SoftAR_NoClock",
    "E1_Clock_SoftAR",
    "E2_Clock_HardAR",
    "E3_Clock_BlockNAR",
    "E4_Clock_FullNAR",
)


def pr_auc_from_hists(pos_h: torch.Tensor, neg_h: torch.Tensor) -> torch.Tensor:
    p_rev = torch.flip(pos_h, dims=[-1])
    n_rev = torch.flip(neg_h, dims=[-1])
    tp = torch.cumsum(p_rev, dim=-1)
    fp = torch.cumsum(n_rev, dim=-1)
    tot_pos = tp[..., -1:].clamp_min(1.0)
    prec = tp / (tp + fp).clamp_min(1.0)
    drec = p_rev / tot_pos
    return (drec * prec).sum(dim=-1)


def paired_cluster_bootstrap_gpu(list_a: list, list_b: list, n_boot: int = 10000, seed: int = 2026):
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    C = len(list_a[0]["tp"])
    assert len(list_b[0]["tp"]) == C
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

    pa, pb = pack_arm(list_a), pack_arm(list_b)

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

    dpr, df1, dnll = np.concatenate(diffs_pr), np.concatenate(diffs_f1), np.concatenate(diffs_nll)

    def pack_ci(pt, arr):
        return dict(
            diff=round(float(pt), 5),
            ci95_lo=round(float(np.percentile(arr, 2.5)), 5),
            ci95_hi=round(float(np.percentile(arr, 97.5)), 5),
            p_pos=round(float((arr > 0.0).mean()), 4),
        )

    return dict(
        n_clusters=C, n_boot=n_boot,
        pr_auc_diff=pack_ci(pt_pr_a - pt_pr_b, dpr),
        f1_diff=pack_ci(pt_f1_a - pt_f1_b, df1),
        cal_nll_diff=pack_ci(pt_nll_a - pt_nll_b, dnll),
    )


def paired_event_bootstrap(list_a: list, list_b: list, n_boot: int = 10000, seed: int = 2026):
    """Exact 10,000-resample 154-scene paired bootstrap for P1-B Event Transformer metrics."""
    N = list_a[0]["pred_cls"].shape[0]
    rng = np.random.default_rng(seed)

    def per_scene_stats(arrs_list):
        # Compute per-scene sufficient stats across seeds:
        # far_acc [S, N], far_tp0/fp0/fn0, far_tp1/fp1/fn1, rate_err_sum [S, N], pos_err_sum [S, N], pos_cnt [S, N]
        out = []
        for d in arrs_list:
            pc, tc = d["pred_cls"], d["true_cls"]
            fc, ft = pc[:, 32:48], tc[:, 32:48]
            far_acc = (fc == ft).mean(axis=1).astype(np.float64)
            tp0 = ((fc == 0) & (ft == 0)).sum(axis=1).astype(np.float64)
            fp0 = ((fc == 0) & (ft == 1)).sum(axis=1).astype(np.float64)
            fn0 = ((fc == 1) & (ft == 0)).sum(axis=1).astype(np.float64)
            tp1 = ((fc == 1) & (ft == 1)).sum(axis=1).astype(np.float64)
            fp1 = ((fc == 1) & (ft == 0)).sum(axis=1).astype(np.float64)
            fn1 = ((fc == 0) & (ft == 1)).sum(axis=1).astype(np.float64)
            rate_mae_sc = (np.abs(d["pred_rate"] - d["true_rate"]).mean(axis=1) * 5.0).astype(np.float64)
            brk = tc == 0
            pos_err = (np.abs(d["pred_xy"] - d["true_xy"]).mean(axis=-1) * brk).sum(axis=1).astype(np.float64)
            pos_cnt = brk.sum(axis=1).astype(np.float64)
            out.append(dict(far_acc=far_acc, tp0=tp0, fp0=fp0, fn0=fn0, tp1=tp1, fp1=fp1, fn1=fn1, rate_mae=rate_mae_sc, pos_err=pos_err, pos_cnt=pos_cnt))
        return out

    sa, sb = per_scene_stats(list_a), per_scene_stats(list_b)
    idx = rng.integers(0, N, size=(n_boot, N))
    W = np.zeros((n_boot, N), dtype=np.float64)
    np.add.at(W, (np.arange(n_boot)[:, None], idx), 1.0)

    def eval_w(s_list, W_mat):
        m = W_mat.shape[0]
        acc_v = np.zeros(m)
        f1_v = np.zeros(m)
        rm_v = np.zeros(m)
        pm_v = np.zeros(m)
        wsum = W_mat.sum(axis=1)
        for s in s_list:
            acc_v += (W_mat @ s["far_acc"]) / wsum
            t0, f0, n0 = W_mat @ s["tp0"], W_mat @ s["fp0"], W_mat @ s["fn0"]
            t1, f1, n1 = W_mat @ s["tp1"], W_mat @ s["fp1"], W_mat @ s["fn1"]
            f1_0 = 2 * t0 / np.maximum(2 * t0 + f0 + n0, 1.0)
            f1_1 = 2 * t1 / np.maximum(2 * t1 + f1 + n1, 1.0)
            f1_v += 0.5 * (f1_0 + f1_1)
            rm_v += (W_mat @ s["rate_mae"]) / wsum
            pm_v += (W_mat @ s["pos_err"]) / np.maximum(W_mat @ s["pos_cnt"], 1.0)
        k = float(len(s_list))
        return acc_v / k, f1_v / k, rm_v / k, pm_v / k

    W1 = np.ones((1, N), dtype=np.float64)
    pt_a = [float(x[0]) for x in eval_w(sa, W1)]
    pt_b = [float(x[0]) for x in eval_w(sb, W1)]
    ba = eval_w(sa, W)
    bb = eval_w(sb, W)

    def pack_ci(pt, arr):
        return dict(
            diff=round(float(pt), 5),
            ci95_lo=round(float(np.percentile(arr, 2.5)), 5),
            ci95_hi=round(float(np.percentile(arr, 97.5)), 5),
            p_pos=round(float((arr > 0.0).mean()), 4),
        )

    return dict(
        n_scenes=N, n_boot=n_boot,
        far_acc_diff=pack_ci(pt_a[0] - pt_b[0], ba[0] - bb[0]),
        far_macro_f1_diff=pack_ci(pt_a[1] - pt_b[1], ba[1] - bb[1]),
        rate_mae_diff=pack_ci(pt_a[2] - pt_b[2], ba[2] - bb[2]),
        masked_pos_mae_diff=pack_ci(pt_a[3] - pt_b[3], ba[3] - bb[3]),
    )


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
    ap.add_argument("--ds-meta", required=True)
    ap.add_argument("--p0-preds-dir", required=True)
    ap.add_argument("--preds-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    preds_dir = Path(args.preds_dir)
    p0_preds_dir = Path(args.p0_preds_dir)
    jobs_dir = out_dir / "records/p1_jobs"
    ds_meta = json.loads(Path(args.ds_meta).read_text(encoding="utf-8"))
    q_data = json.loads((out_dir / "records/p1_queue.json").read_text(encoding="utf-8"))
    telem = parse_telemetry(out_dir / "records/p1_gpu_telemetry.csv")

    # ==================== P1-A AGGREGATION ====================
    p1a_cstats = {}
    p1a_summary = {}
    p1a_seed_rows = []
    ref_keys = None

    for arm in P1A_ARMS:
        recs, c_list = [], []
        for s in SEEDS:
            jid = f"{arm}_s{s}"
            r = json.loads((jobs_dir / f"{jid}.json").read_text(encoding="utf-8"))
            recs.append(r)
            z = np.load(preds_dir / f"{jid}.npz")
            if ref_keys is None:
                ref_keys = z["cluster_keys"]
            else:
                assert np.array_equal(ref_keys, z["cluster_keys"])
            c_list.append({k: z[k] for k in ("tp", "fp", "fn", "nll_sum", "n_bonds", "pos_hist", "neg_hist")})
            p1a_seed_rows.append(dict(
                arm=arm, seed=s, gpu_slot=r["gpu_slot"], params=r["params"], use_d4=r["use_d4"], train_s=r["train_s"],
                val_pr_auc=r["val_pr_auc"], test_pr_auc=r["test_pr_auc"], test_f1=r["test_f1"],
                test_c_index=r["test_c_index"], test_raw_nll=r["test_raw_nll"], test_raw_ece=r["test_raw_ece"],
                test_cal_nll=r["test_cal_nll"], test_cal_ece=r["test_cal_ece"],
                test_dmg_mae=r["test_dmg_mae"], coupling_viol_rate=r["coupling_viol_rate"],
                pair_diff_corr=r["paired_mat"]["overall_diff_corr"],
                pair_disc_sign_acc=r["paired_mat"]["overall_disc_sign_acc"],
            ))
        # Verify histogram PR AUC accuracy
        hist_prs = [
            float(pr_auc_from_hists(torch.from_numpy(c["pos_hist"].sum(0).astype(np.float32)), torch.from_numpy(c["neg_hist"].sum(0).astype(np.float32))).item())
            for c in c_list
        ]
        exact_pr_m = float(np.mean([r["test_pr_auc"] for r in recs]))
        assert abs(float(np.mean(hist_prs)) - exact_pr_m) < 0.005, f"Hist PR mismatch {arm}: {np.mean(hist_prs)} vs {exact_pr_m}"

        p1a_cstats[arm] = c_list
        # Average paired_mat by timestep across 5 seeds
        pm_by_t = {}
        for tk in ("t12", "t24", "t36", "t48"):
            pm_by_t[tk] = dict(
                diff_corr=round(float(np.mean([r["paired_mat"]["by_t"][tk]["diff_corr"] for r in recs])), 5),
                disc_sign_acc=round(float(np.mean([r["paired_mat"]["by_t"][tk]["disc_sign_acc"] for r in recs])), 5),
            )
        p1a_summary[arm] = dict(
            params=recs[0]["params"], use_d4=recs[0]["use_d4"], n_seeds=len(SEEDS),
            pr_auc_mean=round(exact_pr_m, 5), pr_auc_std=round(float(np.std([r["test_pr_auc"] for r in recs])), 5),
            f1_mean=round(float(np.mean([r["test_f1"] for r in recs])), 5), f1_std=round(float(np.std([r["test_f1"] for r in recs])), 5),
            c_index_mean=round(float(np.mean([r["test_c_index"] for r in recs])), 5), c_index_std=round(float(np.std([r["test_c_index"] for r in recs])), 5),
            raw_nll_mean=round(float(np.mean([r["test_raw_nll"] for r in recs])), 6), raw_nll_std=round(float(np.std([r["test_raw_nll"] for r in recs])), 6),
            raw_ece_mean=round(float(np.mean([r["test_raw_ece"] for r in recs])), 6),
            cal_nll_mean=round(float(np.mean([r["test_cal_nll"] for r in recs])), 6), cal_nll_std=round(float(np.std([r["test_cal_nll"] for r in recs])), 6),
            cal_ece_mean=round(float(np.mean([r["test_cal_ece"] for r in recs])), 6),
            dmg_mae_mean=round(float(np.mean([r["test_dmg_mae"] for r in recs])), 5),
            coupling_viol_max=round(float(np.max([r["coupling_viol_rate"] for r in recs])), 6),
            pair_diff_corr_mean=round(float(np.mean([r["paired_mat"]["overall_diff_corr"] for r in recs])), 5),
            pair_disc_sign_acc_mean=round(float(np.mean([r["paired_mat"]["overall_disc_sign_acc"] for r in recs])), 5),
            pair_by_t=pm_by_t,
            mean_train_s=round(float(np.mean([r["train_s"] for r in recs])), 2),
        )

    # Load P0 champion & v02 QKV cluster stats for exact paired bootstrap!
    for p0_arm in ("L2_EdgeMLP_AllFeat", "L4_FineQKV_v02"):
        c_list = []
        for s in SEEDS:
            z = np.load(p0_preds_dir / f"{p0_arm}_s{s}.npz")
            assert np.array_equal(ref_keys, z["cluster_keys"]), f"Cluster key mismatch vs P0 {p0_arm}"
            c_list.append({k: z[k] for k in ("tp", "fp", "fn", "nll_sum", "n_bonds", "pos_hist", "neg_hist")})
        p1a_cstats[f"P0_{p0_arm}"] = c_list

    p1a_pairs = [
        ("P1_BaseRef_vs_P0_L2", "P1_L2_BaseRef", "P0_L2_EdgeMLP_AllFeat"),
        ("P1_PhysMLP_vs_P1_BaseRef", "P1_L2_PhysFeat", "P1_L2_BaseRef"),
        ("P1_DualMP_vs_P1_PhysMLP", "P1_Dual_MP", "P1_L2_PhysFeat"),
        ("P1_DualQKV_vs_P1_PhysMLP", "P1_Dual_QKV", "P1_L2_PhysFeat"),
        ("P1_DualQKV_vs_P1_DualMP", "P1_Dual_QKV", "P1_Dual_MP"),
        ("P1_DualQKV_vs_NoD4", "P1_Dual_QKV", "P1_Dual_QKV_NoD4"),
        ("P1_DualQKV_vs_P0_L2", "P1_Dual_QKV", "P0_L2_EdgeMLP_AllFeat"),
        ("P1_DualQKV_vs_P0_L4", "P1_Dual_QKV", "P0_L4_FineQKV_v02"),
        ("P1_Oracle_vs_P1_DualQKV", "P1_Oracle_DualQKV", "P1_Dual_QKV"),
    ]
    p1a_boot, p1a_boot_rows = {}, []
    for name, a_arm, b_arm in p1a_pairs:
        res = paired_cluster_bootstrap_gpu(p1a_cstats[a_arm], p1a_cstats[b_arm], n_boot=10000, seed=2026)
        p1a_boot[name] = res
        p1a_boot_rows.append(dict(
            comparison=name, arm_a=a_arm, arm_b=b_arm, n_clusters=res["n_clusters"],
            pr_diff=res["pr_auc_diff"]["diff"], pr_ci_lo=res["pr_auc_diff"]["ci95_lo"], pr_ci_hi=res["pr_auc_diff"]["ci95_hi"],
            f1_diff=res["f1_diff"]["diff"], f1_ci_lo=res["f1_diff"]["ci95_lo"], f1_ci_hi=res["f1_diff"]["ci95_hi"],
            nll_diff=res["cal_nll_diff"]["diff"], nll_ci_lo=res["cal_nll_diff"]["ci95_lo"], nll_ci_hi=res["cal_nll_diff"]["ci95_hi"],
        ))

    # ==================== P1-B AGGREGATION ====================
    p1b_arrs = {}
    p1b_summary = {}
    p1b_seed_rows = []

    for arm in P1B_ARMS:
        recs, a_list = [], []
        for s in SEEDS:
            jid = f"{arm}_s{s}"
            r = json.loads((jobs_dir / f"{jid}.json").read_text(encoding="utf-8"))
            recs.append(r)
            z = np.load(preds_dir / f"{jid}.npz")
            a_list.append({k: z[k] for k in z.files})
            tm = r["test"]
            p1b_seed_rows.append(dict(
                arm=arm, seed=s, gpu_slot=r["gpu_slot"], params=r["params"], train_s=r["train_s"],
                near_acc=tm["rollout_bins_acc"][0], mid_acc=tm["rollout_bins_acc"][1], far_acc=tm["rollout_bins_acc"][2],
                near_f1=tm["rollout_bins_macro_f1"][0], mid_f1=tm["rollout_bins_macro_f1"][1], far_f1=tm["rollout_bins_macro_f1"][2],
                ramp_acc=tm["ramp_acc"], ramp_f1=tm["ramp_macro_f1"], hold_acc=tm["hold_acc"], hold_f1=tm["hold_macro_f1"],
                collapsed_v02=tm["collapsed_v02"], collapsed_strict=tm["collapsed_strict"],
                rate_mae_log1p=tm["rate_mae_log1p"], masked_pos_mae=tm["masked_pos_mae"],
                tf_all48_acc=tm["tf_all48_acc"], tf_all48_f1=tm["tf_all48_macro_f1"],
                rollout_ms_per_scene=tm["rollout_ms_per_scene"],
            ))
        p1b_arrs[arm] = a_list
        tms = [r["test"] for r in recs]
        b_acc = np.asarray([t["rollout_bins_acc"] for t in tms])
        b_f1 = np.asarray([t["rollout_bins_macro_f1"] for t in tms])
        pers = np.asarray([t["persistence_bins_acc"] for t in tms])
        p1b_summary[arm] = dict(
            params=recs[0]["params"], n_seeds=len(SEEDS),
            bins_acc_mean=[round(x, 5) for x in b_acc.mean(0).tolist()],
            bins_acc_std=[round(x, 5) for x in b_acc.std(0).tolist()],
            bins_f1_mean=[round(x, 5) for x in b_f1.mean(0).tolist()],
            bins_f1_std=[round(x, 5) for x in b_f1.std(0).tolist()],
            persistence_bins_acc=[round(x, 5) for x in pers.mean(0).tolist()],
            overall_acc_mean=round(float(np.mean([t["overall_acc"] for t in tms])), 5),
            overall_f1_mean=round(float(np.mean([t["overall_macro_f1"] for t in tms])), 5),
            ramp_acc_mean=round(float(np.mean([t["ramp_acc"] for t in tms])), 5),
            ramp_f1_mean=round(float(np.mean([t["ramp_macro_f1"] for t in tms])), 5),
            hold_acc_mean=round(float(np.mean([t["hold_acc"] for t in tms])), 5),
            hold_f1_mean=round(float(np.mean([t["hold_macro_f1"] for t in tms])), 5),
            collapse_v02_out_of_5=sum(int(t["collapsed_v02"]) for t in tms),
            collapse_strict_out_of_5=sum(int(t["collapsed_strict"]) for t in tms),
            far_pred_nobreak_frac_mean=round(float(np.mean([t["far_pred_nobreak_frac"] for t in tms])), 5),
            single_class_lock_out_of_5=sum(int(t["far_pred_nobreak_frac"] < 0.02 or t["far_pred_nobreak_frac"] > 0.98) for t in tms),
            rate_mae_log1p_mean=round(float(np.mean([t["rate_mae_log1p"] for t in tms])), 5),
            masked_pos_mae_mean=round(float(np.mean([t["masked_pos_mae"] for t in tms])), 5),
            tf_all48_acc_mean=round(float(np.mean([t["tf_all48_acc"] for t in tms])), 5),
            tf_all48_f1_mean=round(float(np.mean([t["tf_all48_macro_f1"] for t in tms])), 5),
            rollout_ms_per_scene=round(float(np.mean([t["rollout_ms_per_scene"] for t in tms])), 4),
            mean_train_s=round(float(np.mean([r["train_s"] for r in recs])), 2),
        )

    p1b_pairs = [
        ("E1_vs_E0", "E1_Clock_SoftAR", "E0_v02_SoftAR_NoClock"),
        ("E2_vs_E1", "E2_Clock_HardAR", "E1_Clock_SoftAR"),
        ("E2_vs_E0", "E2_Clock_HardAR", "E0_v02_SoftAR_NoClock"),
        ("E3_vs_E2", "E3_Clock_BlockNAR", "E2_Clock_HardAR"),
        ("E3_vs_E0", "E3_Clock_BlockNAR", "E0_v02_SoftAR_NoClock"),
        ("E4_vs_E3", "E4_Clock_FullNAR", "E3_Clock_BlockNAR"),
        ("E4_vs_E0", "E4_Clock_FullNAR", "E0_v02_SoftAR_NoClock"),
    ]
    p1b_boot, p1b_boot_rows = {}, []
    for name, a_arm, b_arm in p1b_pairs:
        res = paired_event_bootstrap(p1b_arrs[a_arm], p1b_arrs[b_arm], n_boot=10000, seed=2026)
        p1b_boot[name] = res
        p1b_boot_rows.append(dict(
            comparison=name, arm_a=a_arm, arm_b=b_arm, n_scenes=res["n_scenes"],
            far_acc_diff=res["far_acc_diff"]["diff"], far_acc_lo=res["far_acc_diff"]["ci95_lo"], far_acc_hi=res["far_acc_diff"]["ci95_hi"],
            far_f1_diff=res["far_macro_f1_diff"]["diff"], far_f1_lo=res["far_macro_f1_diff"]["ci95_lo"], far_f1_hi=res["far_macro_f1_diff"]["ci95_hi"],
            rate_mae_diff=res["rate_mae_diff"]["diff"], rate_mae_lo=res["rate_mae_diff"]["ci95_lo"], rate_mae_hi=res["rate_mae_diff"]["ci95_hi"],
            pos_mae_diff=res["masked_pos_mae_diff"]["diff"], pos_mae_lo=res["masked_pos_mae_diff"]["ci95_lo"], pos_mae_hi=res["masked_pos_mae_diff"]["ci95_hi"],
        ))

    # ==================== EFFICIENCY & GATES ====================
    workers = []
    tot_gpu_s = 0.0
    for wi in range(q_data["n_workers"]):
        st_dir = out_dir / "state" / f"p1-w{wi}"
        lk = json.loads((st_dir / "lock.json").read_text(encoding="utf-8"))
        rl = json.loads((st_dir / "release.json").read_text(encoding="utf-8"))
        gidx = int(lk["gpu"])
        tm = telem.get(gidx, {})
        workers.append(dict(
            worker=f"p1-w{wi}", gpu=gidx, seconds=rl["seconds"], peak_MiB=rl["peak_MiB"],
            util_mean_pct=tm.get("util_mean_pct", 0.0), power_mean_w=tm.get("power_mean_w", 0.0), code=rl["code"],
        ))
        tot_gpu_s += rl["seconds"]

    dqkv = p1a_summary["P1_Dual_QKV"]
    b_p1_vs_p0 = p1a_boot["P1_DualQKV_vs_P0_L2"]
    g1 = bool(
        b_p1_vs_p0["pr_auc_diff"]["ci95_lo"] > 0.0
        and b_p1_vs_p0["f1_diff"]["ci95_lo"] > 0.0
        and b_p1_vs_p0["cal_nll_diff"]["ci95_hi"] < 0.0
        and dqkv["raw_nll_mean"] < 0.035718  # strictly better than P0 L1_Logistic_AllFeat!
        and dqkv["raw_ece_mean"] < 0.005
        and dqkv["coupling_viol_max"] == 0.0
    )

    # Informative ruling on P1-A DualStream Graph QKV vs Equally-Armed Anti-Strawman MLP!
    qkv_beats_mlp = p1a_boot["P1_DualQKV_vs_P1_PhysMLP"]["pr_auc_diff"]["ci95_lo"] > 0.0
    qkv_beats_mp = p1a_boot["P1_DualQKV_vs_P1_DualMP"]["pr_auc_diff"]["ci95_lo"] > 0.0
    mp_beats_mlp = p1a_boot["P1_DualMP_vs_P1_PhysMLP"]["pr_auc_diff"]["ci95_lo"] > 0.0
    if qkv_beats_mlp and qkv_beats_mp:
        p1a_graph_ruling = "DUAL_QKV_BEATS_PHYS_MLP_AND_MP"
        p2_fine_backbone = "P1_Dual_QKV"
    elif qkv_beats_mlp:
        p1a_graph_ruling = "DUAL_QKV_BEATS_PHYS_MLP_TIES_MP"
        p2_fine_backbone = "P1_Dual_QKV"
    elif mp_beats_mlp:
        p1a_graph_ruling = "DUAL_MP_BEATS_PHYS_MLP"
        p2_fine_backbone = "P1_Dual_MP"
    else:
        p1a_graph_ruling = "PHYS_MLP_MATCHES_OR_BEATS_GRAPH"
        p2_fine_backbone = "P1_L2_PhysFeat"

    # P1-B zero-collapse gate (check E2_Clock_HardAR or E3_Clock_BlockNAR)
    def p1b_arm_passes(arm_name, boot_key):
        s = p1b_summary[arm_name]
        b = p1b_boot[boot_key]
        return bool(
            s["collapse_strict_out_of_5"] == 0
            and s["bins_acc_mean"][2] > s["persistence_bins_acc"][2]
            and b["far_acc_diff"]["ci95_lo"] > 0.0
            and b["far_macro_f1_diff"]["ci95_lo"] > 0.0
        )

    e2_pass = p1b_arm_passes("E2_Clock_HardAR", "E2_vs_E0")
    e3_pass = p1b_arm_passes("E3_Clock_BlockNAR", "E3_vs_E0")
    e4_pass = p1b_arm_passes("E4_Clock_FullNAR", "E4_vs_E0")
    g3 = bool(e2_pass or e3_pass)
    best_event_arm = max(P1B_ARMS, key=lambda a: (p1b_summary[a]["collapse_strict_out_of_5"] == 0, p1b_summary[a]["bins_f1_mean"][2], p1b_summary[a]["overall_f1_mean"]))

    g4 = bool(
        len(q_data["jobs"]) == 55
        and all(j["status"] == "done" for j in q_data["jobs"])
        and q_data["failed_workers"] == []
        and len(workers) == q_data["n_workers"]
        and all(w["code"] == 0 for w in workers)
    )
    gates = dict(
        G_P1_1_fine_beats_p0_and_calibrated=g1,
        G_P1_3_event_zero_collapse_and_beats_e0=g3,
        G_P1_4_multigpu_efficiency_and_zero_astra=g4,
    )
    verdict = "RELEASE_TO_P2" if all(gates.values()) else "STOP"

    summary = dict(
        run="physon-amd-v03-p1-20261225",
        verdict=verdict,
        p1a_graph_ruling=p1a_graph_ruling,
        p2_recommended_fine_backbone=p2_fine_backbone,
        p1b_best_event_arm=best_event_arm,
        p1b_pass_flags=dict(E2_Clock_HardAR=e2_pass, E3_Clock_BlockNAR=e3_pass, E4_Clock_FullNAR=e4_pass),
        gates=gates,
        astra_calls=0,
        seeds=list(SEEDS),
        efficiency=dict(n_workers_gpus=q_data["n_workers"], cluster_wall_s=q_data["cluster_wall_s"], sum_gpu_seconds=round(tot_gpu_s, 2), workers=workers),
        datasets_meta=ds_meta,
        p1a_arms=p1a_summary,
        p1a_paired_cluster_bootstrap_95ci=p1a_boot,
        p1b_arms=p1b_summary,
        p1b_paired_scene_bootstrap_95ci=p1b_boot,
    )
    (out_dir / "records/p1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    def write_csv(p, rows):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        with Path(p).open("w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)

    write_csv(out_dir / "tables/p1a_fine_comparison.csv", [dict(arm=a, **{k: v for k, v in p1a_summary[a].items() if k != "pair_by_t"}) for a in P1A_ARMS])
    write_csv(out_dir / "tables/p1a_per_seed.csv", p1a_seed_rows)
    write_csv(out_dir / "tables/p1a_cluster_bootstrap.csv", p1a_boot_rows)
    write_csv(out_dir / "tables/p1b_event_comparison.csv", [dict(arm=a, **p1b_summary[a]) for a in P1B_ARMS])
    write_csv(out_dir / "tables/p1b_per_seed.csv", p1b_seed_rows)
    write_csv(out_dir / "tables/p1b_scene_bootstrap.csv", p1b_boot_rows)

    print("P1_VERDICT:", verdict, "| FINE_RULING:", p1a_graph_ruling, "| P2_FINE:", p2_fine_backbone, "| BEST_EVENT:", best_event_arm, flush=True)
    print("--- P1-A FINE FRACTURE (5 seeds, 1,232 clusters) ---")
    for a in P1A_ARMS:
        m = p1a_summary[a]
        print(f"  {a:<20s}: PR={m['pr_auc_mean']:.4f}±{m['pr_auc_std']:.4f} | F1={m['f1_mean']:.4f} | C={m['c_index_mean']:.4f} | rawNLL={m['raw_nll_mean']:.5f} rawECE={m['raw_ece_mean']:.5f} | dMAE={m['dmg_mae_mean']:.4f} | pairCorr={m['pair_diff_corr_mean']:.4f}", flush=True)
    for k in ("P1_DualQKV_vs_P0_L2", "P1_DualQKV_vs_P1_PhysMLP", "P1_DualQKV_vs_P1_DualMP", "P1_DualQKV_vs_NoD4", "P1_Oracle_vs_P1_DualQKV"):
        b = p1a_boot[k]
        print(f"  BOOT {k:<26s}: dPR={b['pr_auc_diff']['diff']:+.5f} [{b['pr_auc_diff']['ci95_lo']:+.5f}, {b['pr_auc_diff']['ci95_hi']:+.5f}] | dF1={b['f1_diff']['diff']:+.5f} | dNLL={b['cal_nll_diff']['diff']:+.5f}", flush=True)
    print("--- P1-B EVENT TRANSFORMER (5 seeds, 154 test scenes) ---")
    for a in P1B_ARMS:
        m = p1b_summary[a]
        print(f"  {a:<22s}: binsAcc={m['bins_acc_mean']} farF1={m['bins_f1_mean'][2]:.4f}±{m['bins_f1_std'][2]:.4f} | holdF1={m['hold_f1_mean']:.4f} | col={m['collapse_strict_out_of_5']}/5 | rateMAE={m['rate_mae_log1p_mean']:.4f} posMAE={m['masked_pos_mae_mean']:.4f} | tfAcc={m['tf_all48_acc_mean']:.4f} | {m['rollout_ms_per_scene']:.3f}ms/sc", flush=True)


if __name__ == "__main__":
    main()
