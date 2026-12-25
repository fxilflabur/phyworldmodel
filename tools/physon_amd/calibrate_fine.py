import json
from pathlib import Path

import numpy as np
import torch

from amd_models import FineFractureNet
from build_amd_dataset import local_topology


def f1(y, p):
    a, b = y > 0.5, p > 0.5
    tp = int((a & b).sum())
    return 2 * tp / max(int(a.sum() + b.sum()), 1)


def auc(y, s):
    pos = y > 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def main(data_path, model_dir):
    d = dict(np.load(data_path))
    model_dir = Path(model_dir)
    ls, ld, lr, _ = local_topology()
    m = FineFractureNet(ls, ld, lr).cuda()
    m.load_state_dict(torch.load(model_dir / "fine.pt", map_location="cuda", weights_only=True))
    m.eval()

    def get(sp):
        pp, yy = [], []
        with torch.no_grad():
            for i in range(0, len(d[f"{sp}_fine_x"]), 128):
                nx = torch.from_numpy(d[f"{sp}_fine_x"][i:i + 128]).cuda()
                ex = torch.from_numpy(d[f"{sp}_fine_ex"][i:i + 128]).cuda()
                _, pb, _ = m(nx, ex)
                act = (ex[:, :, 0] > 0.5).cpu().numpy()
                pp.append(pb.cpu().numpy()[act])
                yy.append(d[f"{sp}_fine_yb"][i:i + 128][act])
        return np.concatenate(pp), np.concatenate(yy)

    vp, vy = get("va")
    tp, ty = get("te")
    best = (0.0, 0.5)
    for th in np.linspace(0.003, 0.8, 500):
        v = f1(vy, vp > th)
        if v > best[0]:
            best = (v, float(th))
    order = np.argsort(-tp)
    prec = np.cumsum(ty[order]) / np.arange(1, len(ty) + 1)
    rec = np.cumsum(ty[order]) / max(ty.sum(), 1)
    pr_auc = float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))
    res = {
        "validation_best_threshold": best[1],
        "validation_f1": best[0],
        "test_f1_at_calibrated_threshold": f1(ty, tp > best[1]),
        "test_pr_auc": pr_auc,
        "test_new_break_auc": auc(ty, tp),
        "test_true_new_count": int(ty.sum()),
        "test_pred_new_count": int((tp > best[1]).sum()),
    }
    (model_dir / "fine_threshold.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res))


if __name__ == "__main__":
    import sys
    main(sys.argv[1], sys.argv[2])
