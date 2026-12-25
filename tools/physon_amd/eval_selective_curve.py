import json
from pathlib import Path

import numpy as np
import torch

from amd_models import FineFractureNet, RiskNet
from build_amd_dataset import CAND_BLOCKS, PATCH, SIDE, local_topology


def f1(y, p):
    a, b = y > 0.5, p > 0.5
    tp = int((a & b).sum())
    return 2 * tp / max(int(a.sum() + b.sum()), 1)


def pr_auc(y, s):
    y = (y > 0.5).astype(float)
    order = np.argsort(-s)
    prec = np.cumsum(y[order]) / np.arange(1, len(y) + 1)
    rec = np.cumsum(y[order]) / max(y.sum(), 1)
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def auc(y, s):
    pos = y > 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / max(pos.sum() * (~pos).sum(), 1))


def best_threshold(y, score):
    best = (0.0, 0.5)
    for th in np.linspace(0.002, 0.8, 400):
        v = f1(y, score > th)
        if v > best[0]:
            best = (v, float(th))
    return best[1]


def main(data_dir, model_dir, out_dir, dataset_npz):
    data_dir, model_dir, out_dir = Path(data_dir), Path(model_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ls, ld, lr, center_idx = local_topology()
    L = len(ls)
    thr = float(json.loads((model_dir / "fine_threshold.json").read_text())["validation_best_threshold"])

    # Calibrate simple strain baseline threshold on validation split only.
    d = dict(np.load(dataset_npz))
    ex_va = d["va_fine_ex"]
    act_va = ex_va[:, :, 0] > 0.5
    st_va = ex_va[:, :, 2][act_va] / 5.0
    y_va = d["va_fine_yb"][act_va]
    strain_thr = best_threshold(y_va, st_va)

    risk = RiskNet().to(device)
    risk.load_state_dict(torch.load(model_dir / "risk.pt", map_location=device, weights_only=True)); risk.eval()
    fm = FineFractureNet(ls, ld, lr).to(device)
    fm.load_state_dict(torch.load(model_dir / "fine.pt", map_location=device, weights_only=True)); fm.eval()

    files = sorted(data_dir.glob("scene_*.npz"))[80:]
    scenes = []
    for f in files:
        z = np.load(f)
        scenes.append({k: z[k] for k in z.files})
    src, dst, rest = scenes[0]["src"], scenes[0]["dst"], scenes[0]["rest"]
    gmap = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(src, dst))}

    block_bonds, bmaps = {}, {}
    for br in range(10):
        for bc in range(10):
            nodes = np.array([r * SIDE + c for r in range(br * 4, br * 4 + 4) for c in range(bc * 4, bc * 4 + 4)])
            block_bonds[(br, bc)] = np.where(np.isin(src, nodes) & np.isin(dst, nodes))[0]
    for br, bc in CAND_BLOCKS:
        r0, c0 = br * 4 - 4, bc * 4 - 4
        arr = []
        for a, b in zip(ls, ld):
            ra, ca = divmod(int(a), PATCH)
            rb, cb = divmod(int(b), PATCH)
            ga, gb = (r0 + ra) * SIDE + (c0 + ca), (r0 + rb) * SIDE + (c0 + cb)
            arr.append(gmap[(min(ga, gb), max(ga, gb))])
        bmaps[(br, bc)] = np.array(arr, dtype=np.int64)

    local_cset = set(center_idx.tolist())
    center_li = [i for i, (la, lb) in enumerate(zip(ls, ld)) if (int(la) in local_cset and int(lb) in local_cset)]
    Ks = (4, 8, 12, 18, 36)
    all_y, all_m, all_s, all_mr, all_rr = [], [], [], [], []
    rng = np.random.default_rng(1234)

    for si, d_scene in enumerate(scenes):
        P, B, D = d_scene["positions"], d_scene["broken"], d_scene["damage"]
        vel = np.zeros_like(P)
        vel[1:-1] = (P[2:] - P[:-2]) / (2 * 0.12)
        vel[0], vel[-1] = P[1] - P[0], P[-1] - P[-2]
        for t in range(8, 52, 4):
            h = 4
            rf = []
            for br, bc in CAND_BLOCKS:
                bi = block_bonds[(br, bc)]
                nodes = np.array([r * SIDE + c for r in range(br * 4, br * 4 + 4) for c in range(bc * 4, bc * 4 + 4)])
                st = (np.linalg.norm(P[t, src[bi]] - P[t, dst[bi]], axis=-1) - rest[bi]) / rest[bi]
                rf.append([P[t, nodes, 0].mean() / 40.0, P[t, nodes, 1].mean() / 40.0, vel[t, nodes, 0].mean() / 5.0, vel[t, nodes, 1].mean() / 5.0, np.mean(np.abs(st)) * 10, np.max(np.abs(st)) * 10 if len(st) else 0, D[t, bi].mean() * 5, np.mean(st * st) * 50 if len(st) else 0, br / 10.0, bc / 10.0])
            with torch.no_grad():
                rs = torch.sigmoid(risk(torch.tensor(np.array(rf, dtype=np.float32), device=device))).cpu().numpy()
            sel_top = {k: set(np.argsort(-rs)[:k].tolist()) for k in Ks}
            sel_rnd = {k: set(rng.choice(36, size=k, replace=False).tolist()) for k in Ks}

            rec_y, rec_m, rec_s, rec_mr, rec_rr = [], [], [], [], []
            for bi_idx, (br, bc) in enumerate(CAND_BLOCKS):
                r0, c0 = br * 4 - 4, bc * 4 - 4
                bmap = bmaps[(br, bc)]
                nodes_local = np.array([(r0 + rr) * SIDE + (c0 + cc) for rr in range(PATCH) for cc in range(PATCH)])
                npos = P[t, nodes_local] - P[t, nodes_local].mean(0)
                nvel = vel[t, nodes_local] / 5.0
                nd = np.zeros(PATCH * PATCH, dtype=np.float32)
                cnt = np.zeros(PATCH * PATCH, dtype=np.float32) + 1e-6
                for li, (la, lb) in enumerate(zip(ls, ld)):
                    val = D[t, bmap[li]]
                    nd[la] += val; nd[lb] += val; cnt[la] += 1; cnt[lb] += 1
                nd /= cnt
                nx = np.concatenate([npos, nvel, nd[:, None], np.ones((PATCH * PATCH, 1), dtype=np.float32)], axis=-1).astype(np.float32)
                cur_l = np.linalg.norm(P[t, src[bmap]] - P[t, dst[bmap]], axis=-1)
                st = (cur_l - rest[bmap]) / rest[bmap]
                ex = np.stack([(1 - B[t, bmap]).astype(np.float32), cur_l / lr, st * 5.0, D[t, bmap], np.full(L, float(d_scene["stiffness_scale"]))], axis=-1).astype(np.float32)
                with torch.no_grad():
                    _, pb, _ = fm(torch.tensor(nx[None], device=device), torch.tensor(ex[None], device=device))
                p_new = pb[0].cpu().numpy()
                for li in center_li:
                    gb = int(bmap[li])
                    if B[t, gb] < 0.5:
                        rec_y.append(float(B[t + h, gb]))
                        rec_m.append(float(p_new[li]))
                        rec_s.append(float(abs(st[li])))
                        rec_mr.append([1.0 if bi_idx in sel_top[k] else 0.0 for k in Ks])
                        rec_rr.append([1.0 if bi_idx in sel_rnd[k] else 0.0 for k in Ks])
            all_y.append(rec_y); all_m.append(rec_m); all_s.append(rec_s)
            all_mr.append(rec_mr); all_rr.append(rec_rr)

    y = np.concatenate([np.asarray(v) for v in all_y])
    m = np.concatenate([np.asarray(v) for v in all_m])
    s = np.concatenate([np.asarray(v) for v in all_s])
    mr = np.concatenate([np.asarray(v) for v in all_mr])
    rr = np.concatenate([np.asarray(v) for v in all_rr])
    curve = []
    for ki, k in enumerate(Ks):
        pm = np.where(mr[:, ki] > 0.5, m, 0.0)
        pr = np.where(rr[:, ki] > 0.5, m, 0.0)
        curve.append({"k_blocks": k, "fine_compute_fraction": k / 36.0, "pooled_f1_risk": f1(y, pm > thr), "pooled_f1_random": f1(y, pr > thr), "mean_true_new_per_all36": float(y.sum())})
    summary = {
        "model_threshold_from_validation": thr,
        "strain_baseline_threshold_from_validation": strain_thr,
        "pooled_full_compute": {
            "fine_model_f1": f1(y, m > thr),
            "strain_baseline_f1": f1(y, s > strain_thr),
            "fine_model_pr_auc": pr_auc(y, m),
            "strain_baseline_pr_auc": pr_auc(y, s),
            "fine_model_roc_auc": auc(y, m),
            "strain_baseline_roc_auc": auc(y, s),
        },
        "pooled_selective_curve": curve,
        "total_elements_evaluated": int(len(y)),
    }
    (out_dir / "selective_curve.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("POOLED_SELECTIVE_DONE", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    import sys
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
