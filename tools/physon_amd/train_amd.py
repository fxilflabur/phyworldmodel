import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from amd_models import CoarseNet, EventTransformer, FineFractureNet, RiskNet
from build_amd_dataset import local_topology


def auc_score(y_true, y_score):
    y_true, y_score = np.asarray(y_true).astype(int), np.asarray(y_score)
    pos, neg = y_true == 1, y_true == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1)
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def f1_score(y_true, y_pred):
    a, b = np.asarray(y_true) > 0.5, np.asarray(y_pred) > 0.5
    tp, fp, fn = int((a & b).sum()), int((~a & b).sum()), int((a & ~b).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1)


def risk_attention_coverage(model, d, split, device):
    model.eval()
    x = d[f"{split}_risk_x"]
    meta = d[f"{split}_risk_meta"]
    with torch.no_grad():
        scores = np.concatenate([torch.sigmoid(model(torch.from_numpy(x[i:i + 1024]).to(device))).cpu().numpy() for i in range(0, len(x), 1024)])
    groups = {}
    for i, row in enumerate(meta):
        key = (int(row[0]), int(row[1]))
        groups.setdefault(key, []).append((float(scores[i]), int(row[3]), int(row[4])))
    rng = np.random.default_rng(5)
    out = {"groups": 0}
    vals = {k: [[], []] for k in (4, 8, 12)}
    for items in groups.values():
        total = sum(it[2] for it in items)
        if total == 0:
            continue
        for k in vals:
            top = sorted(items, key=lambda z: -z[0])[:k]
            vals[k][0].append(sum(it[1] for it in top) / total)
            rnd = rng.permutation(len(items))[:k]
            vals[k][1].append(sum(items[j][1] for j in rnd) / total)
    n = len(vals[4][0])
    out["groups"] = n
    for k, (top_v, rnd_v) in vals.items():
        out[f"top{k}_recall"] = float(np.mean(top_v)) if n else 0.0
        out[f"random{k}_recall"] = float(np.mean(rnd_v)) if n else 0.0
    return out


def run(data_path, out_dir, epochs_scale=1.0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    d = dict(np.load(data_path))
    metrics = {"device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "modules": {}}
    def ep(n):
        return max(1, int(round(n * epochs_scale)))

    # 1. Risk attention
    t0 = time.time()
    risk = RiskNet().to(device)
    rtr = DataLoader(TensorDataset(torch.from_numpy(d["tr_risk_x"]), torch.from_numpy(d["tr_risk_y"])), batch_size=256, shuffle=True)
    pos_w = torch.tensor(float((1 - d["tr_risk_y"].mean()) / max(d["tr_risk_y"].mean(), 1e-5)), device=device)
    opt = torch.optim.AdamW(risk.parameters(), lr=2e-3, weight_decay=1e-4)
    for _ in range(ep(12)):
        risk.train()
        for x, y in rtr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(risk(x), y, pos_weight=pos_w).backward()
            opt.step()
    risk.eval()
    with torch.no_grad():
        scores = np.concatenate([torch.sigmoid(risk(torch.from_numpy(d["te_risk_x"][i:i + 1024]).to(device))).cpu().numpy() for i in range(0, len(d["te_risk_x"]), 1024)])
    labels = d["te_risk_y"]
    metrics["modules"]["risk_attention"] = {
        "roc_auc": auc_score(labels, scores),
        "accuracy_at_0_5": float(((scores > 0.5) == labels).mean()),
        "pos_rate": float(labels.mean()),
        "attention_coverage_test": risk_attention_coverage(risk, d, "te", device),
        "train_seconds": round(time.time() - t0, 2),
        "parameters": sum(p.numel() for p in risk.parameters()),
    }
    torch.save(risk.state_dict(), out_dir / "risk.pt")

    # 2. Coarse model
    t0 = time.time()
    cm = CoarseNet().to(device)
    ctr = DataLoader(TensorDataset(torch.from_numpy(d["tr_coarse_x"]), torch.from_numpy(np.concatenate([d["tr_coarse_yp"], d["tr_coarse_yv"]], axis=-1))), batch_size=64, shuffle=True)
    opt = torch.optim.AdamW(cm.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(ep(12)):
        cm.train()
        for x, y in ctr:
            x, y = x.to(device), y.to(device)
            p, v = cm(x)
            loss = F.smooth_l1_loss(p, y[:, :, :2]) + 0.3 * F.smooth_l1_loss(v, y[:, :, 2:])
            opt.zero_grad(); loss.backward(); opt.step()
    cm.eval()
    with torch.no_grad():
        errs = []
        for i in range(0, len(d["te_coarse_x"]), 64):
            p, _ = cm(torch.from_numpy(d["te_coarse_x"][i:i + 64]).to(device))
            yp = torch.from_numpy(d["te_coarse_yp"][i:i + 64]).to(device)
            errs.append(((p - yp).abs().mean(-1)).cpu().numpy() * 40.0)
    metrics["modules"]["coarse_model"] = {"test_position_mae_grid_units": float(np.concatenate(errs).mean()), "train_seconds": round(time.time() - t0, 2), "parameters": sum(p.numel() for p in cm.parameters())}
    torch.save(cm.state_dict(), out_dir / "coarse.pt")

    # 3. Fine fracture model
    ls, ld, lr, _ = local_topology()
    t0 = time.time()
    fm = FineFractureNet(ls, ld, lr).to(device)
    ftr = DataLoader(TensorDataset(*[torch.from_numpy(d[f"tr_fine_{k}"]) for k in ("x", "ex", "yp", "yv", "yb", "yd")]), batch_size=32, shuffle=True, num_workers=0)
    opt = torch.optim.AdamW(fm.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep(8) * max(1, len(ftr)))
    for _ in range(ep(8)):
        fm.train()
        for nx, ex, yp, yv, yb, yd in ftr:
            nx, ex, yp, yv, yb, yd = [t.to(device) for t in (nx, ex, yp, yv, yb, yd)]
            pp, pb, pd = fm(nx, ex)
            act = ex[:, :, 0] > 0.5
            loss = F.smooth_l1_loss(pp, yp) + F.binary_cross_entropy(pb[act], yb[act]) + 0.2 * F.smooth_l1_loss(pd, yd)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    fm.eval()
    with torch.no_grad():
        mae, b_f1, base_mae, p_all, b_all, d_mae = [], [], [], [], [], []
        for i in range(0, len(d["te_fine_x"]), 64):
            nx = torch.from_numpy(d["te_fine_x"][i:i + 64]).to(device)
            ex = torch.from_numpy(d["te_fine_ex"][i:i + 64]).to(device)
            pp, pb, pd = fm(nx, ex)
            yp = torch.from_numpy(d["te_fine_yp"][i:i + 64]).to(device)
            yb = d["te_fine_yb"][i:i + 64]
            mae.append(((pp - yp).abs().mean(-1)).cpu().numpy())
            d_mae.append(np.abs(pd.cpu().numpy() - d["te_fine_yd"][i:i + 64]).mean(1))
            act = (ex[:, :, 0] > 0.5).cpu().numpy()
            p_all.append(pb.cpu().numpy()[act]); b_all.append(yb.reshape(-1)[act.reshape(-1)])
            # Constant velocity baseline in model coordinate frame
            ci = fm.center_idx
            base = nx[:, ci, :2] + nx[:, ci, 2:4] * (fm.dt / 5.0)
            base_mae.append(((base - yp).abs().mean(-1)).cpu().numpy())
    p_all, b_all = np.concatenate(p_all), np.concatenate(b_all)
    metrics["modules"]["fine_model"] = {
        "center_position_mae_grid_units": float(np.concatenate(mae).mean()),
        "baseline_constant_velocity_position_mae_grid_units": float(np.concatenate(base_mae).mean()),
        "break_f1_at_0_5": f1_score(b_all, p_all > 0.5),
        "break_auc": auc_score(b_all, p_all),
        "damage_mae": float(np.concatenate(d_mae).mean()),
        "train_seconds": round(time.time() - t0, 2),
        "parameters": sum(p.numel() for p in fm.parameters()),
    }
    torch.save(fm.state_dict(), out_dir / "fine.pt")

    # 4. Event temporal Transformer
    t0 = time.time()
    ev = EventTransformer().to(device)
    etr = DataLoader(TensorDataset(torch.from_numpy(d["tr_ev_seq"]), torch.from_numpy(d["tr_ev_y"])), batch_size=64, shuffle=True)
    opt = torch.optim.AdamW(ev.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(ep(12)):
        ev.train()
        for seq, y in etr:
            seq, y = seq.to(device), y.to(device)
            logits, pay = ev(seq)
            loss = F.cross_entropy(logits, y[:, :2].argmax(1)) + 0.2 * F.l1_loss(pay, y[:, 2:])
            opt.zero_grad(); loss.backward(); opt.step()
    ev.eval()
    with torch.no_grad():
        accs, perr = [], []
        for i in range(0, len(d["te_ev_seq"]), 64):
            seq = torch.from_numpy(d["te_ev_seq"][i:i + 64]).to(device)
            y = torch.from_numpy(d["te_ev_y"][i:i + 64]).to(device)
            logits, pay = ev(seq)
            accs.append((logits.argmax(1) == y[:, :2].argmax(1)).float().cpu().numpy())
            perr.append(F.l1_loss(pay, y[:, 2:]).item())
    full = d["ev_full_tokens"]
    test_seqs = [s for s in full if s is not None][-16:]
    rollout_bins = [[], [], []]
    persist_bins = [[], [], []]
    for tokens in test_seqs:
        context = torch.tensor(tokens[:16][None], dtype=torch.float32, device=device)
        preds = []
        for _ in range(48):
            logits, pay = ev(context)
            probs = torch.softmax(logits, dim=-1)
            tok = torch.cat([probs, pay], dim=-1)
            preds.append(tok[0].detach().cpu().numpy())
            context = torch.cat([context[:, 1:], tok[:, None, :]], dim=1)
        preds = np.asarray(preds)
        truth = tokens[16:64]
        last_type = np.repeat(tokens[15:16, :2], 48, axis=0).argmax(1)
        pred_type = preds[:, :2].argmax(1)
        true_type = truth[:, :2].argmax(1)
        for bi, (a, b) in enumerate([(0, 16), (16, 32), (32, 48)]):
            rollout_bins[bi].append(float((pred_type[a:b] == true_type[a:b]).mean()))
            persist_bins[bi].append(float((last_type[a:b] == true_type[a:b]).mean()))
    metrics["modules"]["event_transformer"] = {
        "teacher_forced_test_type_accuracy": float(np.concatenate(accs).mean()),
        "teacher_forced_payload_mae": float(np.mean(perr)),
        "autoregressive_48_step_type_accuracy_horizons": [float(np.mean(b)) for b in rollout_bins],
        "persistence_baseline_accuracy_horizons": [float(np.mean(b)) for b in persist_bins],
        "train_seconds": round(time.time() - t0, 2),
        "parameters": sum(p.numel() for p in ev.parameters()),
    }
    torch.save(ev.state_dict(), out_dir / "event_transformer.pt")

    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("AMD_TRAINING_DONE", json.dumps(metrics, ensure_ascii=False), flush=True)
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs-scale", type=float, default=1.0)
    a = p.parse_args()
    run(a.data, a.out, a.epochs_scale)
