"""8-GPU Dynamic Work-Stealing Worker for Physon-AMD v0.3 P0 (5 Seeds x 5 Trained Arms).

Features:
  - GPU-resident FP16 patch pack (~2.7 GB total -> zero DataLoader CPU bottleneck!)
  - Exact v0.2 weighted-BCE + damage + L2 delta objective for apples-to-apples v0.2 re-audit
  - Branchless FP32 loss (zero GPU->CPU syncs inside training loop)
  - Smooth 64-grid val threshold for F1 + exact LBFGS val Platt/temperature calibration for NLL & ECE
  - Saves compact 1,232-cluster sufficient statistics (TP/FP/FN, NLL_sum, 2000-bin logit histograms)
    for exact 10,000-resample paired (scene, t) Cluster Bootstrap in aggregate_p0.py!
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from models_p0 import build_arm_model

LOGIT_LO = -14.0
LOGIT_HI = 6.0
N_HIST_BINS = 2000


def claim_next_job(queue_path: Path, lock_path: Path, worker_id: str):
    with lock_path.open("a+") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            q = json.loads(queue_path.read_text(encoding="utf-8"))
            for job in q["jobs"]:
                if job["status"] == "pending":
                    job["status"] = "running"
                    job["worker"] = worker_id
                    job["claimed_at"] = time.time()
                    queue_path.write_text(json.dumps(q, indent=2) + "\n", encoding="utf-8")
                    return job
            return None
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def mark_job_done(queue_path: Path, lock_path: Path, job_id: str, status: str, wall_s: float):
    with lock_path.open("a+") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            q = json.loads(queue_path.read_text(encoding="utf-8"))
            for job in q["jobs"]:
                if job["id"] == job_id:
                    job["status"] = status
                    job["wall_s"] = round(wall_s, 2)
                    job["finished_at"] = time.time()
                    break
            queue_path.write_text(json.dumps(q, indent=2) + "\n", encoding="utf-8")
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def exact_pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = (y_true > 0.5).astype(np.float64)
    tot_pos = y.sum()
    if tot_pos < 0.5:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    y_ord = y[order]
    tp = np.cumsum(y_ord)
    prec = tp / np.arange(1, len(y_ord) + 1, dtype=np.float64)
    rec = tp / tot_pos
    drec = np.diff(np.concatenate(([0.0], rec)))
    return float(np.sum(drec * prec))


def exact_f1(y_true: np.ndarray, pred_pos: np.ndarray) -> float:
    y = y_true > 0.5
    tp = int((y & pred_pos).sum())
    return float(2 * tp / max(int(y.sum() + pred_pos.sum()), 1))


def smooth_best_threshold(y_true: np.ndarray, logits: np.ndarray, n_grid: int = 64):
    """Clean 64-grid threshold selection on validation logits (avoiding noisy 300-point overfit)."""
    pos_l = logits[y_true > 0.5]
    lo = float(np.quantile(pos_l, 0.02)) if len(pos_l) > 0 else float(np.quantile(logits, 0.90))
    hi = float(np.quantile(logits, 0.9995))
    if hi <= lo:
        hi = lo + 1.0
    grid = np.linspace(lo, hi, n_grid)
    best_f1, best_thr = 0.0, 0.0
    for thr in grid:
        v = exact_f1(y_true, logits >= thr)
        if v > best_f1:
            best_f1, best_thr = v, float(thr)
    return best_f1, best_thr


def fit_platt_calibration(val_logits: np.ndarray, val_y: np.ndarray, device: torch.device):
    """Fit 2-parameter (scale, bias) temperature/Platt calibration minimizing unweighted val NLL."""
    lg = torch.from_numpy(val_logits.astype(np.float32)).to(device)
    y = torch.from_numpy(val_y.astype(np.float32)).to(device)
    if len(lg) > 4_000_000:
        idx = torch.randperm(len(lg), device=device)[:4_000_000]
        lg, y = lg[idx], y[idx]
    log_s = torch.nn.Parameter(torch.tensor(0.0, device=device))
    bias = torch.nn.Parameter(torch.tensor(0.0, device=device))
    opt = torch.optim.LBFGS([log_s, bias], lr=0.5, max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        cal = lg * torch.exp(log_s).clamp(0.05, 20.0) + bias
        loss = F.binary_cross_entropy_with_logits(cal, y)
        loss.backward()
        return loss

    opt.step(closure)
    scale = float(torch.exp(log_s).clamp(0.05, 20.0).item())
    b_val = float(bias.item())
    return scale, b_val


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = len(y_true)
    for bi in range(n_bins):
        m = (probs >= edges[bi]) & (probs < edges[bi + 1] if bi < n_bins - 1 else probs <= 1.0)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / N) * abs(float(probs[m].mean()) - float(y_true[m].mean()))
    return float(ece)


@torch.no_grad()
def eval_split_center(model, pack: dict, split: str, center_mask_t: torch.Tensor, device: torch.device, bs: int = 256):
    """Run batched inference on val or test and return flat center-active logits, y_new, dmg_mae, and cluster_ids."""
    model.eval()
    nx_all = pack[f"{split}_nx"]
    ex_all = pack[f"{split}_ex"]
    orc_all = pack[f"{split}_orc"]
    yn_all = pack[f"{split}_yn"]
    yd_all = pack[f"{split}_yd"]
    meta_np = pack[f"{split}_meta"].numpy()
    N = nx_all.shape[0]

    # Map each patch to its (scene_id, t) cluster index 0..C-1
    keys = [int(meta_np[i, 0]) * 100 + int(meta_np[i, 1]) for i in range(N)]
    uniq_keys = sorted(set(keys))
    k2c = {k: idx for idx, k in enumerate(uniq_keys)}
    patch_cid = np.array([k2c[k] for k in keys], dtype=np.int32)

    lg_list, y_list, cid_list = [], [], []
    dmg_abs_sum, dmg_cnt = 0.0, 0
    cm_cpu = center_mask_t.cpu()

    for st in range(0, N, bs):
        en = min(N, st + bs)
        nx = nx_all[st:en].to(device, dtype=torch.float32)
        ex = ex_all[st:en].to(device, dtype=torch.float32)
        orc = orc_all[st:en].to(device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, d_next, _ = model(nx, ex, orc)
        lg_cpu = logits.float().cpu()
        dn_cpu = d_next.float().cpu()
        act_c = (ex_all[st:en, :, 0] > 0.5) & cm_cpu[None, :]
        yn_sub = yn_all[st:en]
        yd_sub = yd_all[st:en].float()

        dmg_abs_sum += float((dn_cpu[act_c] - yd_sub[act_c]).abs().sum().item())
        dmg_cnt += int(act_c.sum().item())

        lg_list.append(lg_cpu[act_c].numpy())
        y_list.append(yn_sub[act_c].numpy())
        # Broadcast patch cluster id to each selected center-active bond
        c_counts = act_c.sum(dim=1).numpy()
        cid_list.append(np.repeat(patch_cid[st:en], c_counts))

    return (
        np.concatenate(lg_list).astype(np.float32),
        np.concatenate(y_list).astype(np.uint8),
        np.concatenate(cid_list).astype(np.int32),
        uniq_keys,
        dmg_abs_sum / max(dmg_cnt, 1),
    )


def build_cluster_stats(logits: np.ndarray, y_true: np.ndarray, cids: np.ndarray, n_clusters: int, thr_logit: float, cal_scale: float, cal_bias: float):
    """Exact per-cluster sufficient statistics for fast 10,000-resample paired cluster bootstrap!"""
    y_f = y_true.astype(np.float64)
    pred = logits >= thr_logit
    tp = np.bincount(cids, weights=(pred & (y_true > 0)).astype(np.float64), minlength=n_clusters)
    fp = np.bincount(cids, weights=(pred & (y_true == 0)).astype(np.float64), minlength=n_clusters)
    fn = np.bincount(cids, weights=((~pred) & (y_true > 0)).astype(np.float64), minlength=n_clusters)

    cal_lg = np.clip(logits.astype(np.float64) * cal_scale + cal_bias, -40.0, 40.0)
    # Numerically stable NLL = log(1 + exp(cal_lg)) - y * cal_lg
    nll_elem = np.logaddexp(0.0, cal_lg) - y_f * cal_lg
    nll_sum = np.bincount(cids, weights=nll_elem, minlength=n_clusters)
    n_bonds = np.bincount(cids, minlength=n_clusters).astype(np.float64)

    # 2,000-bin uniform calibrated-logit histograms per cluster (scale-invariant & exact PR AUC!)
    bins = np.clip(((cal_lg - LOGIT_LO) / (LOGIT_HI - LOGIT_LO) * N_HIST_BINS).astype(np.int32), 0, N_HIST_BINS - 1)
    flat_idx = cids.astype(np.int64) * N_HIST_BINS + bins.astype(np.int64)
    pos_m = y_true > 0
    pos_hist = np.bincount(flat_idx[pos_m], minlength=n_clusters * N_HIST_BINS).reshape(n_clusters, N_HIST_BINS).astype(np.int32)
    neg_hist = np.bincount(flat_idx[~pos_m], minlength=n_clusters * N_HIST_BINS).reshape(n_clusters, N_HIST_BINS).astype(np.int32)

    cal_probs = 1.0 / (1.0 + np.exp(-cal_lg))
    return dict(
        tp=tp.astype(np.int64),
        fp=fp.astype(np.int64),
        fn=fn.astype(np.int64),
        nll_sum=nll_sum.astype(np.float64),
        n_bonds=n_bonds.astype(np.int64),
        pos_hist=pos_hist,
        neg_hist=neg_hist,
        cal_nll=float(nll_sum.sum() / max(n_bonds.sum(), 1.0)),
        cal_ece=compute_ece(y_f, cal_probs, n_bins=15),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-id", required=True)
    ap.add_argument("--queue", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--preds-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t_w0 = time.perf_counter()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    _ = torch.zeros(1, device=device)
    gpu_slot = os.environ.get("WM04_SLOT", "?")

    out_dir = Path(args.out)
    jobs_dir = out_dir / "records/p0_jobs"
    preds_dir = Path(args.preds_dir)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    pack = torch.load(args.pack, map_location="cpu", weights_only=True)
    ls, ld = pack["ls"], pack["ld"]
    cm_t = pack["center_bond_mask"]

    # Preload training tensors directly to GPU VRAM (~750 MB FP16 -> zero host-to-device bottleneck!)
    tr_nx = pack["train_nx"].to(device)
    tr_ex = pack["train_ex"].to(device)
    tr_orc = pack["train_orc"].to(device)
    tr_yn = pack["train_yn"].to(device)
    tr_yd = pack["train_yd"].to(device)
    N_tr = tr_nx.shape[0]
    tr_act_mask = tr_ex[:, :, 0] > 0.5
    act_rate = float(tr_yn[tr_act_mask].float().mean().item())
    pos_w_val = min(120.0, (1.0 - act_rate) / max(act_rate, 1e-5))
    pos_w_t = torch.tensor(pos_w_val, device=device, dtype=torch.float32)

    queue_path = Path(args.queue)
    lock_path = queue_path.with_suffix(".lock")
    done = []

    while True:
        job = claim_next_job(queue_path, lock_path, args.worker_id)
        if job is None:
            break
        t_j0 = time.perf_counter()
        jid, arm, seed = job["id"], job["arm"], int(job["seed"])
        print(f"[{args.worker_id} GPU{gpu_slot}] START {jid} (pos_w={pos_w_val:.1f})", flush=True)

        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(0)

        model = build_arm_model(arm, ls, ld).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        is_linear = arm == "L1_Logistic_AllFeat"
        epochs = 10 if is_linear else 15
        bs = 256 if is_linear else 128
        lr = 5e-3 if is_linear else 1e-3
        steps_per_ep = (N_tr + bs - 1) // bs

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=lr * 0.02)

        best_val_pr = -1.0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        val_every = 3 if not is_linear else 2

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(N_tr, device=device)
            for st in range(0, N_tr, bs):
                idx = perm[st : st + bs]
                nx = tr_nx[idx].float()
                ex = tr_ex[idx].float()
                orc = tr_orc[idx].float()
                yn = tr_yn[idx].float()
                yd = tr_yd[idx].float()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, d_next, delta = model(nx, ex, orc)
                # Branchless FP32 exact v0.2 weighted-BCE + damage + delta L2 loss (zero CPU sync!)
                act = (ex[:, :, 0] > 0.5).float()
                act_cnt = act.sum().clamp_min(1.0)
                bce_raw = F.binary_cross_entropy_with_logits(logits.float(), yn, reduction="none")
                pw = 1.0 + (pos_w_t - 1.0) * yn
                loss_b = (bce_raw * pw * act).sum() / act_cnt
                loss_d = F.smooth_l1_loss(d_next.float(), yd)
                loss_reg = ((delta.float() ** 2) * act).sum() / act_cnt
                loss = loss_b + 0.15 * loss_d + 0.002 * loss_reg

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()

            if (ep + 1) % val_every == 0 or ep == epochs - 1:
                v_lg, v_y, _, _, _ = eval_split_center(model, pack, "val", cm_t, device)
                v_pr = exact_pr_auc(v_y, v_lg)
                if v_pr > best_val_pr:
                    best_val_pr = v_pr
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.to(device)
        train_s = round(time.perf_counter() - t_j0, 2)

        # Final Val threshold & Platt calibration -> deterministic Test evaluation!
        v_lg, v_y, _, _, v_dmae = eval_split_center(model, pack, "val", cm_t, device)
        val_f1, val_thr_logit = smooth_best_threshold(v_y, v_lg, n_grid=64)
        cal_scale, cal_bias = fit_platt_calibration(v_lg, v_y, device)

        t_lg, t_y, t_cids, uniq_keys, t_dmae = eval_split_center(model, pack, "test", cm_t, device)
        test_pr = exact_pr_auc(t_y, t_lg)
        test_f1 = exact_f1(t_y, t_lg >= val_thr_logit)
        cstats = build_cluster_stats(t_lg, t_y, t_cids, len(uniq_keys), val_thr_logit, cal_scale, cal_bias)

        np.savez_compressed(
            preds_dir / f"{jid}.npz",
            cluster_keys=np.asarray(uniq_keys, dtype=np.int32),
            tp=cstats["tp"], fp=cstats["fp"], fn=cstats["fn"],
            nll_sum=cstats["nll_sum"], n_bonds=cstats["n_bonds"],
            pos_hist=cstats["pos_hist"], neg_hist=cstats["neg_hist"],
        )

        j_wall = round(time.perf_counter() - t_j0, 2)
        peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
        rec = dict(
            job=job, worker=args.worker_id, gpu_slot=gpu_slot,
            params=n_params, train_s=train_s, job_wall_s=j_wall, peak_alloc_mib=peak_mib,
            val_pr_auc=round(best_val_pr, 5), val_f1=round(val_f1, 5), val_thr_logit=round(val_thr_logit, 4),
            cal_scale=round(cal_scale, 5), cal_bias=round(cal_bias, 5),
            test_pr_auc=round(test_pr, 5), test_f1=round(test_f1, 5),
            test_cal_nll=round(cstats["cal_nll"], 6), test_cal_ece=round(cstats["cal_ece"], 6),
            test_dmg_mae=round(t_dmae, 5),
            test_pos_rate=round(float(t_y.mean()), 6),
        )
        (jobs_dir / f"{jid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        mark_job_done(queue_path, lock_path, jid, "done", j_wall)
        print(
            f"[{args.worker_id} GPU{gpu_slot}] DONE  {jid:<24s} ({j_wall:5.1f}s params={n_params:6d}) | "
            f"test PR={test_pr:.4f} F1={test_f1:.4f} calNLL={cstats['cal_nll']:.5f} ECE={cstats['cal_ece']:.5f} dMAE={t_dmae:.4f}",
            flush=True,
        )
        done.append(jid)
        del model, opt, sched
        torch.cuda.empty_cache()

    print(f"[{args.worker_id} GPU{gpu_slot}] EXIT cleanly after {len(done)} jobs in {time.perf_counter() - t_w0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
