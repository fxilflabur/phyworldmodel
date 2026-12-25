import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from v2_common import CAND_BLOCKS, BondIndex, block_feature, fine_sample, load_scenes, local_center_bond_mask, local_topology, prepare_scene, f1
from v2_model import BenefitAttentionNet, FineFractureQKVNet


def bce_np(p, y):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def main(data_dir, stage1_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    s1 = json.loads((Path(stage1_dir) / "stage1_fine_metrics.json").read_text())
    base_a, base_b = s1["base_logistic"]["a"], s1["base_logistic"]["b"]
    fine_thr = s1["fine_model"]["model_threshold_from_val"]
    base_thr = s1["fine_model"]["baseline_threshold_from_val"]

    scenes = load_scenes(data_dir)
    prepared = [prepare_scene(d) for d in scenes]
    ls, ld, lr, center_idx = local_topology()
    bi = BondIndex(prepared[0], ls, ld)
    cm = local_center_bond_mask(ls, ld)
    model = FineFractureQKVNet(ls, ld).to(device)
    model.load_state_dict(torch.load(Path(stage1_dir) / "fine_qkv_v2.pt", map_location=device, weights_only=True))
    model.eval()

    times = (12, 16, 20, 24, 28, 32, 36, 40, 44)
    # Cache per scene-time block features, benefit labels and binary prediction masks.
    records = []
    for si, s in enumerate(prepared):
        for t in times:
            feats, bens = [], []
            nx_l, ex_l = [], []
            for br, bc in CAND_BLOCKS:
                bmap = bi.maps[(br, bc)]
                nx, ex, _, _ = fine_sample(s, t, br, bc, bmap, ls, ld, lr, base_a, base_b)
                nx_l.append(nx); ex_l.append(ex); feats.append(block_feature(s, t, br, bc))
            with torch.no_grad():
                p, _, _ = model(torch.from_numpy(np.asarray(nx_l)).to(device), torch.from_numpy(np.asarray(ex_l)).to(device))
            pf = p.cpu().numpy()
            for j, (br, bc) in enumerate(CAND_BLOCKS):
                ex = ex_l[j]
                y = None
                # Recompute new-break target for this exact block (cheap, no model call)
                bmap = bi.maps[(br, bc)]
                h = 4
                y_full = (s["B"][t + h, bmap] & ~s["B"][t, bmap]).astype(np.float32)
                act_c = (ex[:, 0] > 0.5) & cm
                y = y_full[act_c]
                pfb = np.clip(pf[j][act_c], 1e-5, 1 - 1e-5)
                pbb = np.clip(1 / (1 + np.exp(-np.clip(ex[act_c, 5], -60, 60))), 1e-5, 1 - 1e-5)
                gain = float((bce_np(pbb, y) - bce_np(pfb, y)).mean()) if len(y) else 0.0
                bens.append(gain)
            records.append({"si": si, "t": t, "features": np.asarray(feats), "benefit": np.asarray(bens, dtype=np.float32), "nx": nx_l, "ex": ex_l})

    tr_x = np.concatenate([r["features"] for r in records if r["si"] < 64])
    tr_y = np.concatenate([r["benefit"] for r in records if r["si"] < 64])
    att = BenefitAttentionNet(in_dim=10).to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(tr_x), torch.from_numpy(tr_y)), batch_size=256, shuffle=True)
    opt = torch.optim.AdamW(att.parameters(), lr=2e-3, weight_decay=1e-4)
    for _ in range(35):
        att.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = F.mse_loss(att(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
    att.eval()

    # Selective test using binary prediction fusion: fine where selected, strain baseline elsewhere.
    Ks = (4, 8, 12, 18, 36)
    methods = ("benefit_attention", "high_strain", "random")
    agg = {m: {k: [[], []] for k in Ks} for m in methods}  # (tp, truth_or_pred sums via lists)
    # Accumulate global confusion counts for pooled F1, plus baseline-only and all-fine references.
    stats = {m: {k: np.zeros(4) for k in Ks} for m in methods}  # [tp, fp, fn, count]
    ref = {"baseline_only": np.zeros(4), "all_fine": np.zeros(4)}
    rng = np.random.default_rng(321)

    for r in records:
        if r["si"] < 80:
            continue
        feats = r["features"]
        with torch.no_grad():
            pred_ben = att(torch.from_numpy(feats).to(device)).cpu().numpy()
        nx = np.asarray(r["nx"]); ex = np.asarray(r["ex"])
        with torch.no_grad():
            pf, _, _ = model(torch.from_numpy(nx).to(device), torch.from_numpy(ex).to(device))
        pf = pf.cpu().numpy()
        pb = np.asarray([[1 / (1 + np.exp(-np.clip(ex[j][i, 5], -60, 60))) for i in range(ex.shape[1])] for j in range(36)])
        # Binary decisions from validation-calibrated thresholds
        bf = (pf >= fine_thr).astype(float)
        bb = (pb >= base_thr).astype(float)

        y_list, base_bin_list, fine_bin_list, feat_list = [], [], [], []
        s = prepared[int(r["si"])]
        for j, (br, bc) in enumerate(CAND_BLOCKS):
            bmap = bi.maps[(br, bc)]
            y_full = (s["B"][r["t"] + 4, bmap] & ~s["B"][r["t"], bmap]).astype(float)
            act_c = (ex[j][:, 0] > 0.5) & cm
            y_list.append(y_full[act_c])
            base_bin_list.append(bb[j][act_c])
            fine_bin_list.append(bf[j][act_c])
        y_all = np.concatenate(y_list)
        b_all = np.concatenate(base_bin_list)
        f_all = np.concatenate(fine_bin_list)

        def add_conf(arr, y):
            p = arr > 0.5
            yy = y > 0.5
            return np.array([int((p & yy).sum()), int((p & ~yy).sum()), int((~p & yy).sum()), len(y)], dtype=float)

        ref["baseline_only"] += add_conf(b_all, y_all)
        ref["all_fine"] += add_conf(f_all, y_all)
        for m in methods:
            for k in Ks:
                if m == "benefit_attention":
                    sel = set(np.argsort(-pred_ben)[:k].tolist())
                elif m == "high_strain":
                    sel = set(np.argsort(-feats[:, 5])[:k].tolist())
                else:
                    sel = set(rng.choice(36, size=k, replace=False).tolist())
                mix = np.concatenate([fine_bin_list[i] if i in sel else base_bin_list[i] for i in range(36)])
                stats[m][k] += add_conf(mix, y_all)

    def conf_to_metrics(c):
        tp, fp, fn, n = c
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f = 2 * tp / max(2 * tp + fp + fn, 1)
        return {"f1": f, "precision": prec, "recall": rec, "true_positives": int(tp), "predicted_positives": int(tp + fp), "elements": int(n)}

    out = {
        "benefit_label_mean_train": float(tr_y.mean()),
        "reference_baseline_only": conf_to_metrics(ref["baseline_only"]),
        "reference_all_fine": conf_to_metrics(ref["all_fine"]),
        "curves": {},
    }
    for m in methods:
        out["curves"][m] = [{"k": k, "fine_compute_fraction_of_candidate": k / 36.0, **conf_to_metrics(stats[m][k])} for k in Ks]
    torch.save(att.state_dict(), out_dir / "benefit_attention.pt")
    (out_dir / "stage2_attention_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("STAGE2_DONE", json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1], sys.argv[2], sys.argv[3])
