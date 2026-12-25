import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from amd_models import CoarseNet, FineFractureNet, RiskNet
from build_amd_dataset import CAND_BLOCKS, PATCH, SIDE, local_topology


def f1(y, p):
    a, b = y > 0.5, p > 0.5
    tp, fp, fn = int((a & b).sum()), int((~a & b).sum()), int((a & ~b).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1)


def main(data_dir, model_dir, out_dir):
    data_dir, model_dir, out_dir = Path(data_dir), Path(model_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    risk = RiskNet().to(device)
    risk.load_state_dict(torch.load(model_dir / "risk.pt", map_location=device, weights_only=True))
    cm = CoarseNet().to(device)
    cm.load_state_dict(torch.load(model_dir / "coarse.pt", map_location=device, weights_only=True))
    ls, ld, lr, center_idx = local_topology()
    fm = FineFractureNet(ls, ld, lr).to(device)
    fm.load_state_dict(torch.load(model_dir / "fine.pt", map_location=device, weights_only=True))
    risk.eval(); cm.eval(); fm.eval()
    thr_file = model_dir / "fine_threshold.json"
    thr = float(json.loads(thr_file.read_text())["validation_best_threshold"]) if thr_file.exists() else 0.5
    L = len(ls)

    files = sorted(data_dir.glob("scene_*.npz"))[80:]
    scenes = []
    for f in files:
        z = np.load(f)
        scenes.append({k: z[k] for k in z.files})
    src, dst, rest = scenes[0]["src"], scenes[0]["dst"], scenes[0]["rest"]
    gmap = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(src, dst))}
    block_nodes = {(br, bc): np.array([r * SIDE + c for r in range(br * 4, br * 4 + 4) for c in range(bc * 4, bc * 4 + 4)]) for br, bc in [(b // 10, b % 10) for b in range(100)]}
    block_bonds = {}
    for br in range(10):
        for bc in range(10):
            nodes = block_nodes[(br, bc)]
            block_bonds[(br, bc)] = np.where(np.isin(src, nodes) & np.isin(dst, nodes))[0]
    bmaps = {}
    for br, bc in CAND_BLOCKS:
        r0, c0 = br * 4 - 4, bc * 4 - 4
        arr = []
        for a, b in zip(ls, ld):
            ra, ca = divmod(int(a), PATCH)
            rb, cb = divmod(int(b), PATCH)
            ga, gb = (r0 + ra) * SIDE + (c0 + ca), (r0 + rb) * SIDE + (c0 + cb)
            arr.append(gmap[(min(ga, gb), max(ga, gb))])
        bmaps[(br, bc)] = np.array(arr, dtype=np.int64)

    # Precompute all local bond pairs for fine input
    local_bonds_src, local_bonds_dst = ls, ld

    metrics = {"scenes": len(scenes), "positions_mae": {"coarse_only": [], "hybrid_risk_top8": [], "hybrid_random8": [], "oracle_top8": []}, "break_f1_new_bonds": {"strain_threshold_baseline": [], "hybrid_risk_top8": [], "hybrid_random8": []}, "risk_recall": {"top8": [], "random8": []}, "local_gain": {m: {"pos_gain_coarse_minus_fine": [], "f1_gain_fine_minus_persist": [], "selected_new_break_density": []} for m in ("risk", "random", "oracle")}}
    vis_candidates = []

    for si, d in enumerate(scenes):
        P, B, D = d["positions"], d["broken"], d["damage"]
        init_cut = d["init_cut"]
        vel = np.zeros_like(P)
        vel[1:-1] = (P[2:] - P[:-2]) / (2 * 0.12)
        vel[0], vel[-1] = P[1] - P[0], P[-1] - P[-2]
        # Compute patch inputs on demand from simulation positions and bond damage.
        for t in range(8, 52, 4):
            h = 4
            rfeatures = []
            for br, bc in CAND_BLOCKS:
                bi = block_bonds[(br, bc)]
                nodes = block_nodes[(br, bc)]
                st = (np.linalg.norm(P[t, src[bi]] - P[t, dst[bi]], axis=-1) - rest[bi]) / rest[bi]
                rfeatures.append([P[t, nodes, 0].mean() / 40.0, P[t, nodes, 1].mean() / 40.0, vel[t, nodes, 0].mean() / 5.0, vel[t, nodes, 1].mean() / 5.0, np.mean(np.abs(st)) * 10, np.max(np.abs(st)) * 10 if len(st) else 0, D[t, bi].mean() * 5, np.mean(st * st) * 50 if len(st) else 0, br / 10.0, bc / 10.0])
            rf = np.array(rfeatures, dtype=np.float32)
            with torch.no_grad():
                rscore = torch.sigmoid(risk(torch.tensor(rf, device=device))).cpu().numpy()
            top_risk_idx = set(np.argsort(-rscore)[:8].tolist())
            rng = np.random.default_rng(1000 + si * 100 + t)
            top_rand_idx = set(rng.choice(36, size=8, replace=False).tolist())
            future_new_counts = []
            for idx, (br, bc) in enumerate(CAND_BLOCKS):
                bi = block_bonds[(br, bc)]
                future_new_counts.append(int((B[t + h] & ~B[t] & ~init_cut)[bi].sum()))
            top_oracle_idx = set(np.argsort(-np.array(future_new_counts))[:8].tolist())
            total_new = max(sum(future_new_counts), 1)
            metrics["risk_recall"]["top8"].append(sum(future_new_counts[i] for i in top_risk_idx) / total_new)
            metrics["risk_recall"]["random8"].append(sum(future_new_counts[i] for i in top_rand_idx) / total_new)

            # Coarse model on 10x10 group grid
            cx = np.zeros((100, 7), dtype=np.float32)
            for br in range(10):
                for bc in range(10):
                    gi, nodes, bi = br * 10 + bc, block_nodes[(br, bc)], block_bonds[(br, bc)]
                    st = (np.linalg.norm(P[t, src[bi]] - P[t, dst[bi]], axis=-1) - rest[bi]) / rest[bi]
                    cx[gi] = [P[t, nodes, 0].mean() / 40.0, P[t, nodes, 1].mean() / 40.0, vel[t, nodes, 0].mean() / 5.0, vel[t, nodes, 1].mean() / 5.0, np.mean(np.abs(st)) * 10, D[t, bi].mean() * 5, np.mean(st * st) * 20]
            with torch.no_grad():
                cp_next, _ = cm(torch.tensor(cx[None], device=device))
            cp_next = cp_next[0].cpu().numpy() * 40.0
            cp_now = cx[:, :2] * 40.0

            coarse_pos = P[t].copy()
            for br in range(10):
                for bc in range(10):
                    gi, nodes = br * 10 + bc, block_nodes[(br, bc)]
                    coarse_pos[nodes] += (cp_next[gi] - cp_now[gi])

            def run_mode(selected_idx):
                pos_pred = coarse_pos.copy()
                broken_pred = B[t].copy().astype(np.float32)
                for i in selected_idx:
                    br, bc = CAND_BLOCKS[i]
                    r0, c0 = br * 4 - 4, bc * 4 - 4
                    bmap = bmaps[(br, bc)]
                    nodes_local = np.array([(r0 + rr) * SIDE + (c0 + cc) for rr in range(PATCH) for cc in range(PATCH)])
                    center_nodes = nodes_local[center_idx]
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
                    ex = np.stack([(1 - B[t, bmap]).astype(np.float32), cur_l / lr, st * 5.0, D[t, bmap], np.full(L, float(d["stiffness_scale"]))], axis=-1).astype(np.float32)
                    with torch.no_grad():
                        pp, pb, _ = fm(torch.tensor(nx[None], device=device), torch.tensor(ex[None], device=device))
                    pp = pp[0].cpu().numpy() + P[t, nodes_local].mean(0)
                    pos_pred[center_nodes] = pp
                    center_set = set(center_nodes.tolist())
                    center_bond_mask = np.array([(int(src[bi]) in center_set) and (int(dst[bi]) in center_set) for bi in bmap])
                    upd = center_bond_mask & (B[t, bmap] < 0.5)
                    broken_pred[bmap[upd]] = (pb[0].cpu().numpy()[upd] > thr).astype(np.float32)
                return pos_pred, broken_pred

            truth_p = P[t + h]
            cand_nodes = np.concatenate([block_nodes[b] for b in CAND_BLOCKS])
            pos_risk, br_risk = run_mode(top_risk_idx)
            pos_rand, br_rand = run_mode(top_rand_idx)
            pos_oracle, _ = run_mode(top_oracle_idx)
            for name, pred_p in (("coarse_only", coarse_pos), ("hybrid_risk_top8", pos_risk), ("hybrid_random8", pos_rand), ("oracle_top8", pos_oracle)):
                metrics["positions_mae"][name].append(float(np.abs(pred_p[cand_nodes] - truth_p[cand_nodes]).mean()))

            eval_bonds = np.concatenate([block_bonds[CAND_BLOCKS[i]] for i in range(36)])
            truth_b = B[t + h, eval_bonds].astype(float)
            cur_unbroken = B[t, eval_bonds] < 0.5
            truth_new = truth_b[cur_unbroken]
            cur_stretch = np.abs((np.linalg.norm(P[t, src[eval_bonds]] - P[t, dst[eval_bonds]], axis=-1) - rest[eval_bonds]) / rest[eval_bonds])[cur_unbroken]
            strain_f1 = f1(truth_new, (cur_stretch > 0.055).astype(float))
            metrics["break_f1_new_bonds"]["strain_threshold_baseline"].append(strain_f1)
            metrics["break_f1_new_bonds"]["hybrid_risk_top8"].append(f1(truth_new, (br_risk[eval_bonds] > 0.5)[cur_unbroken].astype(float)))
            metrics["break_f1_new_bonds"]["hybrid_random8"].append(f1(truth_new, (br_rand[eval_bonds] > 0.5)[cur_unbroken].astype(float)))

            for mname, sel, pred_p, pred_b in (("risk", top_risk_idx, pos_risk, br_risk), ("random", top_rand_idx, pos_rand, br_rand), ("oracle", top_oracle_idx, pos_oracle, None)):
                sel_nodes = np.unique(np.concatenate([block_nodes[CAND_BLOCKS[i]] for i in sel]))
                sel_bonds = np.where(np.isin(src, sel_nodes) & np.isin(dst, sel_nodes) & (B[t, np.arange(len(rest))] < 0.5))[0]
                c_mae = float(np.abs(coarse_pos[sel_nodes] - truth_p[sel_nodes]).mean())
                f_mae = float(np.abs(pred_p[sel_nodes] - truth_p[sel_nodes]).mean())
                if pred_b is None:
                    _, pred_b = run_mode(sel)
                t_new = B[t + h, sel_bonds].astype(float)
                f_p = f1(t_new, (pred_b[sel_bonds] > 0.5).astype(float))
                st_sel = np.abs((np.linalg.norm(P[t, src[sel_bonds]] - P[t, dst[sel_bonds]], axis=-1) - rest[sel_bonds]) / rest[sel_bonds])
                f_base = f1(t_new, (st_sel > 0.055).astype(float))
                new_in_sel = sum(future_new_counts[i] for i in sel)
                g = metrics["local_gain"][mname]
                g["pos_gain_coarse_minus_fine"].append(c_mae - f_mae)
                g["f1_gain_fine_minus_persist"].append(f_p - f_base)
                g["selected_new_break_density"].append(new_in_sel / max(len(sel_nodes), 1))

            vis_candidates.append((sum(future_new_counts), si, t, rscore, top_risk_idx, truth_b, br_risk[eval_bonds]))

    def summarize(x):
        if isinstance(x, dict):
            return {k: summarize(v) for k, v in x.items()}
        return float(np.mean(x))
    summary = summarize(metrics)
    (out_dir / "hybrid_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Draw two fracture/attention comparison figures from highest-break moments
    vis_candidates.sort(key=lambda x: -x[0])
    for rank, item in enumerate(vis_candidates[:2]):
        _, si, t, rscore, top_idx, truth_b, pred_b = item
        d = scenes[si]
        P = d["positions"]
        im = Image.new("RGB", (1500, 520), "white")
        dr = ImageDraw.Draw(im)
        dr.text((15, 10), f"Scene {80+si} t={t} -> t+4 | panels: risk attention / ground-truth future breaks / hybrid predicted breaks", fill=(20, 20, 20))
        pos = P[t]
        xmin, ymin = pos.min(0)
        xmax, ymax = pos.max(0)
        scale = min(410.0 / max(xmax - xmin + 1.0, 1.0), 410.0 / max(ymax - ymin + 1.0, 1.0))
        mx, my = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        def proj(x, y, ox, oy):
            return ox + 225 + (x - mx) * scale, oy + 225 - (y - my) * scale
        for panel in range(3):
            ox, oy = 20 + panel * 495, 45
            dr.rectangle((ox, oy, ox + 450, oy + 450), outline=(80, 80, 80))
            for j in range(len(rscore)):
                br, bc = CAND_BLOCKS[j]
                nodes = block_nodes[(br, bc)]
                cxm, cym = float(pos[nodes, 0].mean()), float(pos[nodes, 1].mean())
                px, py = proj(cxm, cym, ox, oy)
                r = 2.0 * scale
                alpha = float(np.clip((rscore[j] - rscore.min()) / max(float(rscore.max() - rscore.min()), 1e-6), 0, 1))
                col = (int(240 * alpha), int(210 * (1 - alpha)), 90)
                if panel == 0:
                    dr.rectangle((px - r, py - r, px + r, py + r), fill=col, outline=(0, 120, 40) if j in top_idx else None)
            if panel > 0:
                bonds_to_draw = truth_b if panel == 1 else pred_b
                ev_bonds = np.concatenate([block_bonds[b] for b in CAND_BLOCKS])
                for bidx, is_b in zip(ev_bonds, bonds_to_draw):
                    if is_b > 0.5:
                        x1, y1 = pos[src[bidx]]
                        x2, y2 = pos[dst[bidx]]
                        px1, py1 = proj(x1, y1, ox, oy)
                        px2, py2 = proj(x2, y2, ox, oy)
                        dr.line((px1, py1, px2, py2), fill=(220, 30, 30) if panel == 1 else (30, 90, 220), width=1)
            dr.text((ox + 5, oy + 455), ["Risk score (green outline=top8)", "True broken bonds at t+4", "Predicted broken bonds (hybrid)"][panel], fill=(20, 20, 20))
        im.save(out_dir / f"hybrid_eval_{rank}.png")

    print("HYBRID_EVAL_DONE", json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


if __name__ == "__main__":
    import sys
    main(sys.argv[1], sys.argv[2], sys.argv[3])
