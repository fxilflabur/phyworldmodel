import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from v2_common import (CAND_BLOCKS, best_threshold, f1, fit_strain_logistic, load_scenes, local_center_bond_mask, local_topology, pr_auc, prepare_scene, fine_sample, BondIndex)
from v2_model import FineFractureQKVNet


def main(data_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    device = torch.device("cuda:0")
    scenes = load_scenes(data_dir)
    prepared = [prepare_scene(d) for d in scenes]
    ls, ld, lr, center_idx = local_topology()
    bi0 = BondIndex(prepared[0], ls, ld)
    center_mask = local_center_bond_mask(ls, ld)

    # Fit logistic strain baseline on training scenes only (active bonds, new-break labels).
    st_list, y_list = [], []
    for si in range(64):
        s = prepared[si]
        for t in range(2, 52, 4):
            bmap = bi0.maps[CAND_BLOCKS[(t + si) % len(CAND_BLOCKS)]]
            st_list.append(s["stretch"][t, bmap])
            y_list.append((s["B"][t + 4, bmap] & ~s["B"][t, bmap]).astype(np.float32))
    st_all, y_all = np.concatenate(st_list), np.concatenate(y_list)
    base_a, base_b = fit_strain_logistic(st_all, y_all, epochs=800)
    print("BASE_LOGISTIC", base_a, base_b, flush=True)

    xs, exs, ys, yds, metas = [], [], [], [], []
    rng = np.random.default_rng(777)
    for si, s in enumerate(prepared):
        if si < 64:
            for t in range(2, 52, 4):
                chosen = rng.choice(len(CAND_BLOCKS), size=8, replace=False)
                for ci in chosen:
                    br, bc = CAND_BLOCKS[ci]
                    nx, ex, yn, yd = fine_sample(s, t, br, bc, bi0.maps[(br, bc)], ls, ld, lr, base_a, base_b)
                    xs.append(nx); exs.append(ex); ys.append(yn); yds.append(yd); metas.append([si, t, br * 10 + bc])
        else:
            # Validation and test both cover all 36 candidate blocks at fixed times (no random patch sampling bias).
            for t in (12, 24, 36, 44):
                for br, bc in CAND_BLOCKS:
                    nx, ex, yn, yd = fine_sample(s, t, br, bc, bi0.maps[(br, bc)], ls, ld, lr, base_a, base_b)
                    xs.append(nx); exs.append(ex); ys.append(yn); yds.append(yd); metas.append([si, t, br * 10 + bc])

    nx_a, ex_a, yn_a, yd_a, meta_a = map(np.asarray, (xs, exs, ys, yds, metas))
    tr = meta_a[:, 0] < 64
    va = (meta_a[:, 0] >= 64) & (meta_a[:, 0] < 80)
    te = meta_a[:, 0] >= 80

    model = FineFractureQKVNet(ls, ld).to(device)
    loader = DataLoader(TensorDataset(*[torch.from_numpy(a[tr]) for a in (nx_a, ex_a, yn_a, yd_a)]), batch_size=32, shuffle=True)
    act_rate = float(yn_a[tr][ex_a[tr][:, :, 0] > 0.5].mean())
    pos_w = torch.tensor(min(120.0, (1.0 - act_rate) / max(act_rate, 1e-5)), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12 * len(loader))
    for ep in range(12):
        model.train()
        losses = []
        for nx, ex, yn, yd in loader:
            nx, ex, yn, yd = [t.to(device) for t in (nx, ex, yn, yd)]
            p, d, delta = model(nx, ex)
            act = ex[:, :, 0] > 0.5
            # Weighted BCE through log-loss formula for stable pos_weight
            pw = torch.where(yn[act] > 0.5, pos_w, torch.tensor(1.0, device=device))
            loss_b = -(pw * yn[act] * torch.log(p[act].clamp(1e-6, 1 - 1e-6)) + (1 - yn[act]) * torch.log((1 - p[act]).clamp(1e-6, 1 - 1e-6))).mean()
            loss = loss_b + 0.15 * F.smooth_l1_loss(d, yd) + 0.002 * (delta[act] ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            losses.append(float(loss.detach()))
        print("FINE_V2_EPOCH", ep + 1, float(np.mean(losses)), flush=True)

    model.eval()
    def infer(mask_sel):
        pm, dm, xm, ym, xb = [], [], [], [], []
        with torch.no_grad():
            ids = np.where(mask_sel)[0]
            for i in range(0, len(ids), 128):
                ii = ids[i:i + 128]
                p, d, _ = model(torch.from_numpy(nx_a[ii]).to(device), torch.from_numpy(ex_a[ii]).to(device))
                act = (ex_a[ii][:, :, 0] > 0.5)
                for j in range(len(ii)):
                    cm = center_mask & act[j]
                    pm.append(p[j].cpu().numpy()[cm])
                    dm.append(d[j].cpu().numpy()[cm])
                    xm.append(ex_a[ii[j]][:, 2][cm] / 5.0)  # raw current stretch
                    xb.append(ex_a[ii[j]][:, 5][cm])  # baseline logit
                    ym.append(yn_a[ii[j]][cm])
        return np.concatenate(pm), np.concatenate(dm), np.concatenate(xm), np.concatenate(xb), np.concatenate(ym)

    vp, vd, vx_st, vx_bl, vy = infer(va)
    tp, td, tx_st, tx_bl, ty = infer(te)
    # Baseline probabilities from logistic parameters
    def sig(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))
    vb_p, tb_p = sig(vx_bl), sig(tx_bl)
    _, base_thr = best_threshold(vy, vb_p)
    model_thr_f1, model_thr = best_threshold(vy, vp)
    result = {
        "base_logistic": {"a": base_a, "b": base_b},
        "fine_model": {
            "parameters": sum(p.numel() for p in model.parameters()),
            "center_pr_auc": pr_auc(ty, tp),
            "baseline_pr_auc": pr_auc(ty, tb_p),
            "center_f1_at_calibrated_threshold": f1(ty, tp >= model_thr),
            "baseline_f1_at_calibrated_threshold": f1(ty, tb_p >= base_thr),
            "model_threshold_from_val": model_thr,
            "baseline_threshold_from_val": base_thr,
            "val_model_f1": model_thr_f1,
            "test_pos_rate_center": float(ty.mean()),
        },
    }
    # True damage MAE computed separately
    torch.save(model.state_dict(), out_dir / "fine_qkv_v2.pt")
    (out_dir / "stage1_fine_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("STAGE1_DONE", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1], sys.argv[2])
