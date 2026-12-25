import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import FlatMLP, VoxelLinkGNN


class WDataset(Dataset):
    def __init__(self, a, split, prior_mode="P+"):
        self.nx = a[f"{split}_nx"].copy()
        self.ex = a[f"{split}_ex"].copy()
        self.gx = a[f"{split}_gx"].copy()
        self.yp = a[f"{split}_yp"].copy()
        self.yv = a[f"{split}_yv"].copy()
        self.ys = a[f"{split}_ys"].copy()
        self.tol = a[f"{split}_tol"].copy()
        self.k = a[f"{split}_k"].copy()
        if prior_mode == "P0":
            self.nx[:, :, 8:13] = 0.0
        elif prior_mode == "P-":
            rng = np.random.default_rng(771)
            for i in range(len(self.nx)):
                k = int(self.k[i])
                perm = rng.permutation(k)
                self.nx[i, :k, 8:12] = self.nx[i, :k, 8:12][perm].copy()
                self.nx[i, :k, 12] = np.clip(self.nx[i, :k, 12][perm].copy() + 0.15, 0, 1)

    def __len__(self):
        return len(self.nx)

    def __getitem__(self, i):
        return (
            torch.from_numpy(self.nx[i]), torch.from_numpy(self.ex[i]), torch.from_numpy(self.gx[i]),
            torch.from_numpy(self.yp[i]), torch.from_numpy(self.yv[i]), torch.from_numpy(self.ys[i]),
            torch.from_numpy(self.an[i]) if hasattr(self, "an") else torch.from_numpy(np.ones(16, dtype=np.float32)),
            torch.tensor(self.tol[i], dtype=torch.float32),
        )


@torch.no_grad()
def eval_dataset(model, ds, device):
    model.eval()
    n = len(ds)
    sums = np.zeros(5, dtype=np.float64)
    by_k = {}
    bs = 256
    for start in range(0, n, bs):
        end = min(n, start + bs)
        nx = torch.tensor(ds.nx[start:end], device=device)
        ex = torch.tensor(ds.ex[start:end], device=device)
        gx = torch.tensor(ds.gx[start:end], device=device)
        yp = torch.tensor(ds.yp[start:end], device=device)
        yv = torch.tensor(ds.yv[start:end], device=device)
        ys = torch.tensor(ds.ys[start:end], device=device)
        pm = (nx[:, :, 13:14] > 0.5).float()
        pred_p, pred_v, pred_s = model(nx, ex, gx)
        p_err = ((pred_p - yp).abs() * pm).sum((1, 2)) / (pm.sum((1, 2)) * 3).clamp_min(1)
        ndm = pm * (nx[:, :, 7:8] < 0.01).float()
        np_err = ((pred_p - yp).abs() * ndm).sum((1, 2)) / (ndm.sum((1, 2)) * 3).clamp_min(1)
        v_err = ((pred_v - yv).abs() * pm).sum((1, 2)) / (pm.sum((1, 2)) * 3).clamp_min(1)
        ea = ex[:, :, 0] > 0.5
        s_abs = (pred_s - ys).abs()
        s_err = torch.stack([s_abs[i][ea[i]].mean() if ea[i].any() else torch.tensor(0.0, device=device) for i in range(len(nx))])
        tol = torch.tensor(ds.tol[start:end], device=device)
        pas = (p_err <= tol).float()
        vals = torch.stack([p_err, np_err, v_err, s_err, pas], dim=1).mean(0).cpu().numpy()
        sums += vals * (end - start)
        for i in range(end - start):
            k = int(ds.k[start + i])
            by_k.setdefault(k, []).append([p_err[i].item(), np_err[i].item(), v_err[i].item(), s_err[i].item(), pas[i].item()])
    out = {
        "position_mae_m": float(sums[0] / n),
        "non_driver_position_mae_m": float(sums[1] / n),
        "velocity_mae_m_s": float(sums[2] / n),
        "strain_mae": float(sums[3] / n),
        "tolerance_pass_rate": float(sums[4] / n),
        "samples": n,
        "by_k": {},
    }
    for k, rows in sorted(by_k.items()):
        r = np.array(rows).mean(0)
        out["by_k"][str(k)] = {
            "position_mae_m": float(r[0]),
            "non_driver_position_mae_m": float(r[1]),
            "tolerance_pass_rate": float(r[4]),
            "samples": len(rows),
        }
    return out


def train_model(kind, a, device, epochs=10, batch_size=128):
    torch.manual_seed(42)
    np.random.seed(42)
    model = VoxelLinkGNN() if kind == "gnn" else FlatMLP()
    model.to(device)
    train_loader = DataLoader(WDataset(a, "train"), batch_size=batch_size, shuffle=True, num_workers=0)
    val_ds = WDataset(a, "val")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * max(1, len(train_loader)))
    best_val = float("inf")
    best_state = None
    history = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        losses = []
        for nx, ex, gx, yp, yv, ys, _, tol in train_loader:
            nx, ex, gx, yp, yv, ys, tol = [x.to(device) for x in (nx, ex, gx, yp, yv, ys, tol)]
            pred_p, pred_v, pred_s = model(nx, ex, gx)
            pm = (nx[:, :, 13:14] > 0.5).float()
            w = (0.05 / tol)[:, None, None].clamp(0.5, 3.0)
            loss_p = (F.smooth_l1_loss(pred_p, yp, reduction="none") * pm * w).sum() / (pm.sum() * 3).clamp_min(1)
            loss_v = (F.smooth_l1_loss(pred_v, yv, reduction="none") * pm).sum() / (pm.sum() * 3).clamp_min(1)
            loss_s = (F.smooth_l1_loss(pred_s, ys, reduction="none") * (ex[:, :, 0] > 0.5).float()).mean()
            loss = loss_p + 0.5 * loss_v + 0.2 * loss_s
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
        val = eval_dataset(model, val_ds, device)
        history.append({"epoch": ep + 1, "train_loss": float(np.mean(losses)), "val_position_mae": val["position_mae_m"]})
        if val["position_mae_m"] < best_val:
            best_val = val["position_mae_m"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(kind, "epoch", ep + 1, "train", round(history[-1]["train_loss"], 5), "val_p_mae", round(val["position_mae_m"], 5), flush=True)
    model.load_state_dict(best_state)
    model.to(device)
    return model, {"parameters": sum(p.numel() for p in model.parameters()), "train_seconds": round(time.time() - t0, 2), "history": history}


def run(data_path, out_dir, epochs=10):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    a = dict(np.load(data_path))
    result = {"device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "models": {}}
    for kind in ("gnn", "mlp"):
        model, info = train_model(kind, a, device, epochs=epochs)
        torch.save(model.state_dict(), out_dir / f"{kind}.pt")
        info["eval"] = {}
        for split in ("test_id", "test_unseen_scale", "test_ood_topology"):
            info["eval"][split] = {}
            for prior in ("P+", "P0", "P-"):
                info["eval"][split][prior] = eval_dataset(model, WDataset(a, split, prior), device)
        result["models"][kind] = info
    (out_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TRAINING_COMPLETE", json.dumps({k: {s: v[s]["P+"]["position_mae_m"] for s in v} for k, v in {m: result["models"][m]["eval"] for m in result["models"]}.items()}, ensure_ascii=False), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=10)
    a = p.parse_args()
    run(a.data, a.out, a.epochs)
