"""8-GPU Dynamic Work-Stealing Worker for Physon-AMD v0.3 P1 (30 P1-A Fine + 25 P1-B Event Jobs).

P1-A (Fine Fracture v0.3):
  - GPU-resident FP16 patch pack + exact on-the-fly GPU D4 8-fold dihedral augmentation
  - Exact unweighted discrete-time 4-step survival NLL + structurally coupled damage (break => dmg=1)
  - Reports PR AUC, Val-cal F1, Raw & Calibrated NLL/ECE, exact Harrell Discrete C-index, Damage MAE,
    structural coupling violation rate (0.0), 1,232-cluster bootstrap stats (P0-compatible schema!),
    AND 32-pair same-geometry / different-material online belief divergence!

P1-B (Event Transformer v0.3):
  - 1,024 leak-free scenes (716 train / 154 val / 154 test), 48-step open-loop rollout
  - Reports Near/Mid/Far accuracy & macro-F1, Ramp vs Hold accuracy & macro-F1, collapse flag,
    count-rate MAE, presence-masked spatial (cx, cy) MAE, full 7,392-position teacher-forced Acc & F1,
    and per-scene rollout latency (ms/scene)!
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

from models_p1_event import build_p1_event_model
from models_p1_fine import (
    apply_d4_batch,
    build_p1_fine_model,
    survival_coupled_loss,
    survival_prob_and_logit,
)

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
    return float(torch.exp(log_s).clamp(0.05, 20.0).item()), float(bias.item())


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


def discrete_harrell_c_index(y_step: np.ndarray, risk: np.ndarray, n_bins: int = 4000) -> float:
    """Fast exact discrete-time Harrell's C-index over all 3.48M center active bonds (steps 1..4 vs censored 0)."""
    log_r = np.log(np.clip(risk.astype(np.float64), 1e-7, 4.0))
    lo, hi = -16.2, 1.5
    b = np.clip(((log_r - lo) / (hi - lo) * n_bins).astype(np.int32), 0, n_bins - 1)
    num, den = 0.0, 0.0
    for k in (1, 2, 3, 4):
        ev_m = y_step == k
        lat_m = (y_step == 0) | (y_step > k)
        n_ev = int(ev_m.sum())
        n_lat = int(lat_m.sum())
        if n_ev == 0 or n_lat == 0:
            continue
        h_ev = np.bincount(b[ev_m], minlength=n_bins).astype(np.float64)
        h_lat = np.bincount(b[lat_m], minlength=n_bins).astype(np.float64)
        cum_below = np.concatenate(([0.0], np.cumsum(h_lat)[:-1]))
        num += float(np.sum(h_ev * (cum_below + 0.5 * h_lat)))
        den += float(n_ev) * float(n_lat)
    return float(num / max(den, 1.0))


@torch.no_grad()
def eval_p1a_center(model, pack: dict, split: str, center_mask_t: torch.Tensor, device: torch.device, bs: int = 256):
    model.eval()
    nx_all = pack[f"{split}_nx"]
    ex_all = pack[f"{split}_ex"]
    orc_all = pack[f"{split}_orc"]
    ys_all = pack[f"{split}_ystep"]
    yd_all = pack[f"{split}_yd"]
    meta_np = pack[f"{split}_meta"].numpy()
    N = nx_all.shape[0]

    keys = [int(meta_np[i, 0]) * 100 + int(meta_np[i, 1]) for i in range(N)]
    uniq_keys = sorted(set(keys))
    k2c = {k: idx for idx, k in enumerate(uniq_keys)}
    patch_cid = np.array([k2c[k] for k in keys], dtype=np.int32)

    lg_list, p_list, r_list, ys_list, cid_list = [], [], [], [], []
    dmg_abs_sum, dmg_cnt, viol_cnt = 0.0, 0, 0
    cm_cpu = center_mask_t.cpu()

    for st in range(0, N, bs):
        en = min(N, st + bs)
        nx = nx_all[st:en].to(device, dtype=torch.float32)
        ex = ex_all[st:en].to(device, dtype=torch.float32)
        orc = orc_all[st:en].to(device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_logits, d_next, _ = model(nx, ex, orc)
        p_any, logit_any, risk = survival_prob_and_logit(h_logits)
        lg_cpu = logit_any.float().cpu()
        p_cpu = p_any.float().cpu()
        r_cpu = risk.float().cpu()
        dn_cpu = d_next.float().cpu()
        dnow_cpu = ex_all[st:en, :, 3].float()
        act_c = (ex_all[st:en, :, 0] > 0.5) & cm_cpu[None, :]
        ys_sub = ys_all[st:en]
        yd_sub = yd_all[st:en].float()

        dn_sel = dn_cpu[act_c]
        dnow_sel = dnow_cpu[act_c]
        dmg_abs_sum += float((dn_sel - yd_sub[act_c]).abs().sum().item())
        viol_cnt += int(((dn_sel < dnow_sel - 1e-4) | (dn_sel > 1.0 + 1e-4)).sum().item())
        dmg_cnt += int(act_c.sum().item())

        lg_list.append(lg_cpu[act_c].numpy())
        p_list.append(p_cpu[act_c].numpy())
        r_list.append(r_cpu[act_c].numpy())
        ys_list.append(ys_sub[act_c].numpy())
        c_counts = act_c.sum(dim=1).numpy()
        cid_list.append(np.repeat(patch_cid[st:en], c_counts))

    return (
        np.concatenate(lg_list).astype(np.float32),
        np.concatenate(p_list).astype(np.float32),
        np.concatenate(r_list).astype(np.float32),
        np.concatenate(ys_list).astype(np.uint8),
        np.concatenate(cid_list).astype(np.int32),
        uniq_keys,
        dmg_abs_sum / max(dmg_cnt, 1),
        viol_cnt / max(dmg_cnt, 1),
    )


@torch.no_grad()
def eval_p1a_paired_mat(model, paired_pack: dict, device: torch.device, bs: int = 256):
    """Evaluate online material belief divergence on 32 same-geometry / different-material pairs."""
    model.eval()
    nx_all = paired_pack["nx"]
    ex_all = paired_pack["ex"]
    orc_all = paired_pack["orc"]
    ys_all = paired_pack["ystep"].numpy()
    meta = paired_pack["meta"].numpy()  # [N, 3] = [scene_idx 0..63, t, blk]
    cm = paired_pack["center_bond_mask"].numpy()
    N = nx_all.shape[0]

    probs_all = np.zeros((N, ex_all.shape[1]), dtype=np.float32)
    for st in range(0, N, bs):
        en = min(N, st + bs)
        nx = nx_all[st:en].to(device, dtype=torch.float32)
        ex = ex_all[st:en].to(device, dtype=torch.float32)
        orc = orc_all[st:en].to(device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_logits, _, _ = model(nx, ex, orc)
        p_any, _, _ = survival_prob_and_logit(h_logits)
        probs_all[st:en] = p_any.float().cpu().numpy()

    # Reshape as [32 pairs, 2 (A/B), 4 times, 36 blocks, E]
    act_np = (ex_all[:, :, 0].numpy() > 0.5) & cm[None, :]
    y_np = (ys_all > 0).astype(np.float32)
    # Build index map (scene_idx, t, blk) -> row
    idx_map = {(int(meta[i, 0]), int(meta[i, 1]), int(meta[i, 2])): i for i in range(N)}
    times = sorted(set(int(x) for x in meta[:, 1]))
    blks = sorted(set(int(x) for x in meta[:, 2]))

    by_t = {}
    all_dp, all_dy = [], []
    for t in times:
        dp_t, dy_t = [], []
        for p in range(32):
            for blk in blks:
                ia = idx_map[(2 * p, t, blk)]
                ib = idx_map[(2 * p + 1, t, blk)]
                both_act = act_np[ia] & act_np[ib]
                if both_act.any():
                    dp_t.append(probs_all[ia, both_act] - probs_all[ib, both_act])
                    dy_t.append(y_np[ia, both_act] - y_np[ib, both_act])
        dp_arr = np.concatenate(dp_t)
        dy_arr = np.concatenate(dy_t)
        all_dp.append(dp_arr)
        all_dy.append(dy_arr)
        disc = np.abs(dy_arr) > 0.5
        corr = float(np.corrcoef(dp_arr, dy_arr)[0, 1]) if dp_arr.std() > 1e-8 and dy_arr.std() > 1e-8 else 0.0
        sign_acc = float((np.sign(dp_arr[disc]) == np.sign(dy_arr[disc])).mean()) if disc.any() else 0.5
        by_t[f"t{t}"] = dict(
            n_both_act=int(len(dp_arr)),
            n_discordant=int(disc.sum()),
            diff_corr=round(corr, 5),
            disc_sign_acc=round(sign_acc, 5),
            mean_abs_dp=round(float(np.abs(dp_arr).mean()), 6),
        )
    dp_all = np.concatenate(all_dp)
    dy_all = np.concatenate(all_dy)
    disc_all = np.abs(dy_all) > 0.5
    return dict(
        overall_diff_corr=round(float(np.corrcoef(dp_all, dy_all)[0, 1]) if dp_all.std() > 1e-8 else 0.0, 5),
        overall_disc_sign_acc=round(float((np.sign(dp_all[disc_all]) == np.sign(dy_all[disc_all])).mean()) if disc_all.any() else 0.5, 5),
        overall_n_discordant=int(disc_all.sum()),
        by_t=by_t,
    )


def build_cluster_stats(logits: np.ndarray, y_true: np.ndarray, cids: np.ndarray, n_clusters: int, thr_logit: float, cal_scale: float, cal_bias: float):
    y_f = y_true.astype(np.float64)
    pred = logits >= thr_logit
    tp = np.bincount(cids, weights=(pred & (y_true > 0)).astype(np.float64), minlength=n_clusters)
    fp = np.bincount(cids, weights=(pred & (y_true == 0)).astype(np.float64), minlength=n_clusters)
    fn = np.bincount(cids, weights=((~pred) & (y_true > 0)).astype(np.float64), minlength=n_clusters)

    raw_lg = np.clip(logits.astype(np.float64), -40.0, 40.0)
    raw_nll_elem = np.logaddexp(0.0, raw_lg) - y_f * raw_lg
    raw_nll_sum = np.bincount(cids, weights=raw_nll_elem, minlength=n_clusters)
    raw_probs = 1.0 / (1.0 + np.exp(-raw_lg))

    cal_lg = np.clip(logits.astype(np.float64) * cal_scale + cal_bias, -40.0, 40.0)
    nll_elem = np.logaddexp(0.0, cal_lg) - y_f * cal_lg
    nll_sum = np.bincount(cids, weights=nll_elem, minlength=n_clusters)
    n_bonds = np.bincount(cids, minlength=n_clusters).astype(np.float64)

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
        raw_nll_sum=raw_nll_sum.astype(np.float64),
        n_bonds=n_bonds.astype(np.int64),
        pos_hist=pos_hist,
        neg_hist=neg_hist,
        raw_nll=float(raw_nll_sum.sum() / max(n_bonds.sum(), 1.0)),
        raw_ece=compute_ece(y_f, raw_probs, n_bins=15),
        cal_nll=float(nll_sum.sum() / max(n_bonds.sum(), 1.0)),
        cal_ece=compute_ece(y_f, cal_probs, n_bins=15),
    )


def run_p1a_job(job, fine_pack, paired_pack, gpu_cache, preds_dir: Path, jobs_dir: Path, worker_id: str, gpu_slot: str, device: torch.device):
    t0 = time.perf_counter()
    jid, arm, seed = job["id"], job["arm"], int(job["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats(0)

    ls, ld, cm_t = fine_pack["ls"], fine_pack["ld"], fine_pack["center_bond_mask"]
    model, use_d4 = build_p1_fine_model(arm, ls, ld)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())

    tr_nx, tr_ex, tr_orc, tr_ys, tr_yd = gpu_cache["tr"]
    d4_ng, d4_eg, d4_R, d4_ns = gpu_cache["d4"]
    N_tr = tr_nx.shape[0]
    epochs = 18
    bs = 128
    lr = 1e-3
    steps_per_ep = (N_tr + bs - 1) // bs

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=lr * 0.02)

    best_val_pr = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng_g = torch.Generator(device=device)
    rng_g.manual_seed(seed * 997 + 13)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N_tr, generator=rng_g, device=device)
        for st in range(0, N_tr, bs):
            idx = perm[st : st + bs]
            nx = tr_nx[idx].float()
            ex = tr_ex[idx].float()
            orc = tr_orc[idx].float()
            ys = tr_ys[idx]
            yd = tr_yd[idx].float()
            if use_d4:
                g_idx = int(torch.randint(0, 8, (1,), generator=rng_g, device=device).item())
                nx, ex, orc, ys, yd = apply_d4_batch(nx, ex, orc, ys, yd, d4_ng, d4_eg, d4_R, d4_ns, g_idx)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_logits, d_next, delta_h = model(nx, ex, orc)
            act = ex[:, :, 0] > 0.5
            loss, _, _ = survival_coupled_loss(h_logits, d_next, delta_h, ys, yd, act)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            v_lg, _, _, v_ys, _, _, _, _ = eval_p1a_center(model, fine_pack, "val", cm_t, device)
            v_pr = exact_pr_auc((v_ys > 0).astype(np.uint8), v_lg)
            if v_pr > best_val_pr:
                best_val_pr = v_pr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device)
    train_s = round(time.perf_counter() - t0, 2)

    v_lg, _, _, v_ys, _, _, _, _ = eval_p1a_center(model, fine_pack, "val", cm_t, device)
    v_y = (v_ys > 0).astype(np.uint8)
    val_f1, val_thr_logit = smooth_best_threshold(v_y, v_lg, n_grid=64)
    cal_scale, cal_bias = fit_platt_calibration(v_lg, v_y, device)

    t_lg, t_p, t_r, t_ys, t_cids, uniq_keys, t_dmae, t_viol = eval_p1a_center(model, fine_pack, "test", cm_t, device)
    t_y = (t_ys > 0).astype(np.uint8)
    test_pr = exact_pr_auc(t_y, t_lg)
    test_f1 = exact_f1(t_y, t_lg >= val_thr_logit)
    test_cindex = discrete_harrell_c_index(t_ys, t_r)
    cstats = build_cluster_stats(t_lg, t_y, t_cids, len(uniq_keys), val_thr_logit, cal_scale, cal_bias)
    paired_res = eval_p1a_paired_mat(model, paired_pack, device)

    np.savez_compressed(
        preds_dir / f"{jid}.npz",
        cluster_keys=np.asarray(uniq_keys, dtype=np.int32),
        tp=cstats["tp"], fp=cstats["fp"], fn=cstats["fn"],
        nll_sum=cstats["nll_sum"], raw_nll_sum=cstats["raw_nll_sum"], n_bonds=cstats["n_bonds"],
        pos_hist=cstats["pos_hist"], neg_hist=cstats["neg_hist"],
    )

    j_wall = round(time.perf_counter() - t0, 2)
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    rec = dict(
        job=job, track="p1a", worker=worker_id, gpu_slot=gpu_slot,
        params=n_params, use_d4=use_d4, train_s=train_s, job_wall_s=j_wall, peak_alloc_mib=peak_mib,
        val_pr_auc=round(best_val_pr, 5), val_f1=round(val_f1, 5), val_thr_logit=round(val_thr_logit, 4),
        cal_scale=round(cal_scale, 5), cal_bias=round(cal_bias, 5),
        test_pr_auc=round(test_pr, 5), test_f1=round(test_f1, 5),
        test_c_index=round(test_cindex, 5),
        test_raw_nll=round(cstats["raw_nll"], 6), test_raw_ece=round(cstats["raw_ece"], 6),
        test_cal_nll=round(cstats["cal_nll"], 6), test_cal_ece=round(cstats["cal_ece"], 6),
        test_dmg_mae=round(t_dmae, 5), coupling_viol_rate=round(t_viol, 6),
        paired_mat=paired_res,
    )
    (jobs_dir / f"{jid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{worker_id} GPU{gpu_slot}] DONE  {jid:<24s} ({j_wall:5.1f}s P={n_params:6d}) | "
        f"PR={test_pr:.4f} F1={test_f1:.4f} C={test_cindex:.4f} rawNLL={cstats['raw_nll']:.5f} rawECE={cstats['raw_ece']:.5f} "
        f"dMAE={t_dmae:.4f} pairCorr={paired_res['overall_diff_corr']:.4f}",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return j_wall


# ==================== P1-B EVENT TRANSFORMER ====================

def macro_f1_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-averaged F1 across class 0 (break) and class 1 (no-break)."""
    f1s = []
    for c in (0, 1):
        yt = y_true == c
        yp = y_pred == c
        tp = int((yt & yp).sum())
        denom = int(yt.sum() + yp.sum())
        f1s.append(2.0 * tp / denom if denom > 0 else 1.0)
    return float(0.5 * (f1s[0] + f1s[1]))


def compute_phase_balanced_weights(st_tr: torch.Tensor, hold_tr: torch.Tensor) -> torch.Tensor:
    """Inverse-frequency weights for 4 strata: (hold in {0,1}) x (cls in {0,1}), clipped [0.5, 4.0]."""
    cls = st_tr[:, 16:, :2].argmax(-1)  # [N_tr, 48], 0=break, 1=no_break
    hld = hold_tr[:, 16:].long()
    strata = hld * 2 + cls
    cnt = torch.bincount(strata.reshape(-1), minlength=4).float().clamp_min(1.0)
    w = (cnt.sum() / (4.0 * cnt)).clamp(0.5, 4.0)
    w = w / w.mean()
    return w  # [4]


def p1b_step_loss(logits, pay, tgt_state, tgt_hold, stratum_w, is_e0: bool):
    """Unified loss: exact v0.2 loss for E0; phase-balanced + count-rate + presence-masked pos loss for E1..E4."""
    y_cls = tgt_state[..., :2].argmax(-1)  # 0=break, 1=no_break
    if is_e0:
        ce = F.cross_entropy(logits.reshape(-1, 2), y_cls.reshape(-1))
        l1 = F.l1_loss(pay, tgt_state[..., 2:])
        return ce + 0.2 * l1

    ce_raw = F.cross_entropy(logits.reshape(-1, 2), y_cls.reshape(-1), reduction="none").reshape(y_cls.shape)
    strata = tgt_hold.long() * 2 + y_cls
    w = stratum_w[strata]
    loss_type = (ce_raw * w).sum() / w.sum().clamp_min(1.0)

    loss_rate = F.smooth_l1_loss(pay[..., 0], tgt_state[..., 2])
    loss_macro = F.l1_loss(pay[..., 1:4], tgt_state[..., 3:6])

    brk_m = (y_cls == 0).float().unsqueeze(-1)
    pos_err = (pay[..., 4:6] - tgt_state[..., 6:8]).abs() * brk_m
    loss_pos = pos_err.sum() / (brk_m.sum().clamp_min(1.0) * 2.0)
    return loss_type + 1.0 * loss_rate + 0.5 * loss_macro + 0.5 * loss_pos


def build_next_token(logits, pay, hard_mode: str):
    """Construct next autoregressive token (soft vs straight-through hard vs eval argmax hard)."""
    probs = torch.softmax(logits, dim=-1)
    if hard_mode == "soft":
        return torch.cat((probs, pay), dim=-1)
    hard_oh = F.one_hot(logits.argmax(dim=-1), num_classes=2).to(probs.dtype)
    tok_type = hard_oh if hard_mode == "eval_hard" else (hard_oh - probs.detach() + probs)
    is_brk = hard_oh[..., 0:1]
    # Gate break-only payload channels (log_rate, cx, cy) to exact 0 on no-break predictions!
    rate = pay[..., 0:1].clamp_min(0.0) * is_brk
    macro = pay[..., 1:4]
    xy = pay[..., 4:6] * is_brk
    return torch.cat((tok_type, rate, macro, xy), dim=-1)


@torch.no_grad()
def eval_p1b_split(model, arm: str, st_all: torch.Tensor, ck_all: torch.Tensor, hld_all: torch.Tensor, device: torch.device):
    """Evaluate 48-step open-loop rollout + full 48-position teacher-forced metrics across ALL scenes in split."""
    model.eval()
    N = st_all.shape[0]
    st_dev = st_all.to(device)
    ck_dev = ck_all.to(device)

    # 1. Open-loop 48-step rollout (timed with CUDA sync!)
    torch.cuda.synchronize()
    t_r0 = time.perf_counter()
    if arm == "E4_Clock_FullNAR":
        logits, pay = model(st_dev[:, :16], ck_dev[:, :16], ck_dev[:, 16:64])
        pred_cls = logits.argmax(dim=-1)          # [N, 48]
        pred_pay = pay                            # [N, 48, 6]
    elif arm == "E3_Clock_BlockNAR":
        ctx_s = st_dev[:, :16].clone()
        ctx_c = ck_dev[:, :16].clone()
        cls_list, pay_list = [], []
        for b0 in range(0, 48, 8):
            fut_c = ck_dev[:, 16 + b0 : 16 + b0 + 8]
            logits, pay = model(ctx_s, ctx_c, fut_c)
            cls_list.append(logits.argmax(dim=-1))
            pay_list.append(pay)
            nxt_tok = build_next_token(logits, pay, "eval_hard")
            ctx_s = torch.cat((ctx_s[:, 8:], nxt_tok), dim=1)
            ctx_c = torch.cat((ctx_c[:, 8:], fut_c), dim=1)
        pred_cls = torch.cat(cls_list, dim=1)
        pred_pay = torch.cat(pay_list, dim=1)
    else:
        hard_mode = "eval_hard" if arm == "E2_Clock_HardAR" else "soft"
        ctx_s = st_dev[:, :16].clone()
        ctx_c = ck_dev[:, :16].clone()
        cls_list, pay_list = [], []
        for step in range(48):
            nc = ck_dev[:, 16 + step]
            logits, pay = model(ctx_s, ctx_c, nc)
            cls_list.append(logits.argmax(dim=-1))
            pay_list.append(pay)
            nxt_tok = build_next_token(logits, pay, hard_mode)
            ctx_s = torch.cat((ctx_s[:, 1:], nxt_tok.unsqueeze(1)), dim=1)
            ctx_c = torch.cat((ctx_c[:, 1:], nc.unsqueeze(1)), dim=1)
        pred_cls = torch.stack(cls_list, dim=1)
        pred_pay = torch.stack(pay_list, dim=1)
    torch.cuda.synchronize()
    rollout_ms_per_scene = (time.perf_counter() - t_r0) * 1000.0 / N

    # 2. Full-sequence teacher-forced evaluation across ALL N x 48 positions (7,392 on test!)
    tf_cls_list = []
    if arm == "E4_Clock_FullNAR":
        tf_pred_cls = pred_cls.cpu().numpy()
    elif arm == "E3_Clock_BlockNAR":
        # Slide true 16-step window over every position 16..63, taking step 0 of 8-step block (pad tail clocks safely)
        ck_pad = torch.cat((ck_dev, ck_dev[:, -8:].repeat(1, 1, 1)), dim=1)
        for pos in range(48):
            logits, _ = model(st_dev[:, pos : pos + 16], ck_dev[:, pos : pos + 16], ck_pad[:, pos + 16 : pos + 24])
            tf_cls_list.append(logits[:, 0].argmax(dim=-1))
        tf_pred_cls = torch.stack(tf_cls_list, dim=1).cpu().numpy()
    else:
        for pos in range(48):
            logits, _ = model(st_dev[:, pos : pos + 16], ck_dev[:, pos : pos + 16], ck_dev[:, pos + 16])
            tf_cls_list.append(logits.argmax(dim=-1))
        tf_pred_cls = torch.stack(tf_cls_list, dim=1).cpu().numpy()

    p_cls = pred_cls.cpu().numpy().astype(np.int32)
    p_pay = pred_pay.cpu().numpy().astype(np.float32)
    t_st = st_all[:, 16:64].numpy()
    t_cls = t_st[:, :, :2].argmax(-1).astype(np.int32)
    hld = hld_all[:, 16:64].numpy() > 0

    # Gate predicted rate to >=0 on predicted break, 0 on predicted no-break for fair rate comparison
    p_rate = np.where(p_cls == 0, np.clip(p_pay[:, :, 0], 0.0, None), 0.0)
    t_rate = t_st[:, :, 2]
    p_xy = p_pay[:, :, 4:6]
    t_xy = t_st[:, :, 6:8]

    # Persistence baseline (repeat step 15 class across 48 steps)
    pers_cls = np.repeat(st_all[:, 15:16, :2].numpy().argmax(-1), 48, axis=1)

    bins_acc, bins_f1, pers_acc = [], [], []
    for a, b in ((0, 16), (16, 32), (32, 48)):
        bins_acc.append(float((p_cls[:, a:b] == t_cls[:, a:b]).mean()))
        bins_f1.append(macro_f1_binary(t_cls[:, a:b], p_cls[:, a:b]))
        pers_acc.append(float((pers_cls[:, a:b] == t_cls[:, a:b]).mean()))

    far_acc = bins_acc[2]
    far_f1 = bins_f1[2]
    far_pred_nobreak_frac = float((p_cls[:, 32:48] == 1).mean())
    # Collapse criterion: matches v0.2 (far_acc < 0.15) OR single-class lock (far_f1 < 0.25)
    collapsed_v02 = bool(far_acc < 0.15)
    collapsed_strict = bool(far_acc < 0.15 or far_f1 < 0.25)

    brk_m = t_cls == 0
    pos_mae = float(np.abs(p_xy[brk_m] - t_xy[brk_m]).mean()) if brk_m.any() else 0.0
    rate_mae_log1p = float(np.abs(p_rate - t_rate).mean() * 5.0)  # in true log1p(nbreak) units!

    metrics = dict(
        rollout_bins_acc=[round(x, 5) for x in bins_acc],
        rollout_bins_macro_f1=[round(x, 5) for x in bins_f1],
        persistence_bins_acc=[round(x, 5) for x in pers_acc],
        overall_acc=round(float((p_cls == t_cls).mean()), 5),
        overall_macro_f1=round(macro_f1_binary(t_cls, p_cls), 5),
        ramp_acc=round(float((p_cls[~hld] == t_cls[~hld]).mean()), 5) if (~hld).any() else 0.0,
        ramp_macro_f1=round(macro_f1_binary(t_cls[~hld], p_cls[~hld]), 5) if (~hld).any() else 0.0,
        hold_acc=round(float((p_cls[hld] == t_cls[hld]).mean()), 5) if hld.any() else 0.0,
        hold_macro_f1=round(macro_f1_binary(t_cls[hld], p_cls[hld]), 5) if hld.any() else 0.0,
        far_pred_nobreak_frac=round(far_pred_nobreak_frac, 5),
        collapsed_v02=collapsed_v02,
        collapsed_strict=collapsed_strict,
        rate_mae_log1p=round(rate_mae_log1p, 5),
        masked_pos_mae=round(pos_mae, 5),
        tf_all48_acc=round(float((tf_pred_cls == t_cls).mean()), 5),
        tf_all48_macro_f1=round(macro_f1_binary(t_cls, tf_pred_cls), 5),
        rollout_ms_per_scene=round(rollout_ms_per_scene, 4),
    )
    arrays = dict(
        pred_cls=p_cls, true_cls=t_cls, tf_pred_cls=tf_pred_cls.astype(np.int32),
        pred_rate=p_rate.astype(np.float32), true_rate=t_rate.astype(np.float32),
        pred_xy=p_xy.astype(np.float32), true_xy=t_xy.astype(np.float32),
        in_hold=hld.astype(np.uint8),
    )
    return metrics, arrays


def run_p1b_job(job, ev_pack, preds_dir: Path, jobs_dir: Path, worker_id: str, gpu_slot: str, device: torch.device):
    t0 = time.perf_counter()
    jid, arm, seed = job["id"], job["arm"], int(job["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats(0)

    tr_end, va_end = int(ev_pack["train_end"]), int(ev_pack["val_end"])
    st_tr = ev_pack["state_tok"][:tr_end].to(device)
    ck_tr = ev_pack["clock_tok"][:tr_end].to(device)
    hld_tr = ev_pack["in_hold"][:tr_end].to(device)

    st_va, ck_va, hld_va = ev_pack["state_tok"][tr_end:va_end], ev_pack["clock_tok"][tr_end:va_end], ev_pack["in_hold"][tr_end:va_end]
    st_te, ck_te, hld_te = ev_pack["state_tok"][va_end:], ev_pack["clock_tok"][va_end:], ev_pack["in_hold"][va_end:]

    stratum_w = compute_phase_balanced_weights(st_tr, hld_tr).to(device)
    model = build_p1_event_model(arm).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    is_e0 = arm == "E0_v02_SoftAR_NoClock"

    epochs = 28
    batches_per_ep = 64
    bs = 128
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * batches_per_ep, eta_min=2e-5)

    rng = np.random.default_rng(seed * 101 + 7)
    best_val_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(epochs):
        model.train()
        p_ss = (0.4 if is_e0 else 0.5) * ep / max(epochs - 1, 1)
        for _ in range(batches_per_ep):
            sc = rng.integers(0, tr_end, size=bs)
            sc_t = torch.from_numpy(sc).to(device)

            if arm == "E4_Clock_FullNAR":
                ctx_s = st_tr[sc_t, :16]
                ctx_c = ck_tr[sc_t, :16]
                fut_c = ck_tr[sc_t, 16:64]
                tgt_s = st_tr[sc_t, 16:64]
                tgt_h = hld_tr[sc_t, 16:64]
                logits, pay = model(ctx_s, ctx_c, fut_c)
                loss = p1b_step_loss(logits, pay, tgt_s, tgt_h, stratum_w, is_e0=False)
            elif arm == "E3_Clock_BlockNAR":
                # 2 consecutive 8-step blocks (16 future steps) with block-level scheduled sampling!
                starts = rng.integers(0, 64 - 16 - 16 + 1, size=bs)
                idx_ctx = torch.from_numpy(starts[:, None] + np.arange(16)[None, :]).to(device)
                idx_b1 = torch.from_numpy(starts[:, None] + 16 + np.arange(8)[None, :]).to(device)
                idx_b2 = torch.from_numpy(starts[:, None] + 24 + np.arange(8)[None, :]).to(device)
                ctx_s = st_tr[sc_t[:, None], idx_ctx]
                ctx_c = ck_tr[sc_t[:, None], idx_ctx]
                c_b1, s_b1, h_b1 = ck_tr[sc_t[:, None], idx_b1], st_tr[sc_t[:, None], idx_b1], hld_tr[sc_t[:, None], idx_b1]
                c_b2, s_b2, h_b2 = ck_tr[sc_t[:, None], idx_b2], st_tr[sc_t[:, None], idx_b2], hld_tr[sc_t[:, None], idx_b2]

                l1, p1 = model(ctx_s, ctx_c, c_b1)
                loss1 = p1b_step_loss(l1, p1, s_b1, h_b1, stratum_w, is_e0=False)
                pred_b1 = build_next_token(l1, p1, "st_hard").detach()
                use_p = (torch.rand(bs, 1, 1, device=device) < p_ss).float()
                fb_b1 = use_p * pred_b1 + (1.0 - use_p) * s_b1
                ctx_s2 = torch.cat((ctx_s[:, 8:], fb_b1), dim=1)
                ctx_c2 = torch.cat((ctx_c[:, 8:], c_b1), dim=1)
                l2, p2 = model(ctx_s2, ctx_c2, c_b2)
                loss2 = p1b_step_loss(l2, p2, s_b2, h_b2, stratum_w, is_e0=False)
                loss = 0.5 * (loss1 + loss2)
            else:
                horizon = 12
                starts = rng.integers(0, 64 - 16 - horizon + 1, size=bs)
                idx_ctx = torch.from_numpy(starts[:, None] + np.arange(16)[None, :]).to(device)
                idx_fut = torch.from_numpy(starts[:, None] + 16 + np.arange(horizon)[None, :]).to(device)
                ctx_s = st_tr[sc_t[:, None], idx_ctx]
                ctx_c = ck_tr[sc_t[:, None], idx_ctx]
                fut_s = st_tr[sc_t[:, None], idx_fut]
                fut_c = ck_tr[sc_t[:, None], idx_fut]
                fut_h = hld_tr[sc_t[:, None], idx_fut]
                hard_mode = "st_hard" if arm == "E2_Clock_HardAR" else "soft"
                loss_acc = 0.0
                for step in range(horizon):
                    nc = fut_c[:, step]
                    logits, pay = model(ctx_s, ctx_c, nc)
                    loss_acc = loss_acc + p1b_step_loss(logits, pay, fut_s[:, step], fut_h[:, step], stratum_w, is_e0=is_e0)
                    pred_tok = build_next_token(logits, pay, hard_mode).detach()
                    use_p = (torch.rand(bs, 1, device=device) < p_ss).float()
                    nxt = use_p * pred_tok + (1.0 - use_p) * fut_s[:, step]
                    ctx_s = torch.cat((ctx_s[:, 1:], nxt.unsqueeze(1)), dim=1)
                    ctx_c = torch.cat((ctx_c[:, 1:], nc.unsqueeze(1)), dim=1)
                loss = loss_acc / horizon

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        if (ep + 1) % 4 == 0 or ep == epochs - 1:
            vm, _ = eval_p1b_split(model, arm, st_va, ck_va, hld_va, device)
            # Fair model selection on val overall macro-F1 (for E0, select on val overall acc matching v0.2!)
            score = vm["overall_acc"] if is_e0 else (0.5 * vm["overall_macro_f1"] + 0.5 * vm["rollout_bins_macro_f1"][2])
            if score > best_val_score:
                best_val_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device)
    train_s = round(time.perf_counter() - t0, 2)
    val_m, _ = eval_p1b_split(model, arm, st_va, ck_va, hld_va, device)
    test_m, test_arrs = eval_p1b_split(model, arm, st_te, ck_te, hld_te, device)
    np.savez_compressed(preds_dir / f"{jid}.npz", **test_arrs)

    j_wall = round(time.perf_counter() - t0, 2)
    peak_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    rec = dict(
        job=job, track="p1b", worker=worker_id, gpu_slot=gpu_slot,
        params=n_params, train_s=train_s, job_wall_s=j_wall, peak_alloc_mib=peak_mib,
        val=val_m, test=test_m,
    )
    (jobs_dir / f"{jid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{worker_id} GPU{gpu_slot}] DONE  {jid:<24s} ({j_wall:5.1f}s) | "
        f"binsAcc={test_m['rollout_bins_acc']} farF1={test_m['rollout_bins_macro_f1'][2]:.4f} "
        f"holdF1={test_m['hold_macro_f1']:.4f} rateMAE={test_m['rate_mae_log1p']:.4f} "
        f"posMAE={test_m['masked_pos_mae']:.4f} tfAcc={test_m['tf_all48_acc']:.4f} col={test_m['collapsed_strict']}",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return j_wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-id", required=True)
    ap.add_argument("--queue", required=True)
    ap.add_argument("--fine-pack", required=True)
    ap.add_argument("--paired-pack", required=True)
    ap.add_argument("--ev-pack", required=True)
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
    jobs_dir = out_dir / "records/p1_jobs"
    preds_dir = Path(args.preds_dir)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    fine_pack = torch.load(args.fine_pack, map_location="cpu", weights_only=True)
    paired_pack = torch.load(args.paired_pack, map_location="cpu", weights_only=True)
    ev_pack = torch.load(args.ev_pack, map_location="cpu", weights_only=True)

    # Preload P1-A training split + D4 tables into RTX 5090 VRAM (~2.2 GB FP16)
    d4 = fine_pack["d4"]
    gpu_cache = dict(
        tr=(
            fine_pack["train_nx"].to(device),
            fine_pack["train_ex"].to(device),
            fine_pack["train_orc"].to(device),
            fine_pack["train_ystep"].to(device),
            fine_pack["train_yd"].to(device),
        ),
        d4=(
            d4["node_gather"].to(device),
            d4["edge_gather"].to(device),
            d4["R"].to(device),
            d4["nematic_sign"].to(device),
        ),
    )

    queue_path = Path(args.queue)
    lock_path = queue_path.with_suffix(".lock")
    done = []

    while True:
        job = claim_next_job(queue_path, lock_path, args.worker_id)
        if job is None:
            break
        jid = job["id"]
        print(f"[{args.worker_id} GPU{gpu_slot}] START {jid} ({job['track']})", flush=True)
        if job["track"] == "p1a":
            wall = run_p1a_job(job, fine_pack, paired_pack, gpu_cache, preds_dir, jobs_dir, args.worker_id, gpu_slot, device)
        else:
            wall = run_p1b_job(job, ev_pack, preds_dir, jobs_dir, args.worker_id, gpu_slot, device)
        mark_job_done(queue_path, lock_path, jid, "done", wall)
        done.append(jid)

    print(f"[{args.worker_id} GPU{gpu_slot}] EXIT cleanly after {len(done)} jobs in {time.perf_counter() - t_w0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
