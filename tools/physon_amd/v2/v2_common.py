import numpy as np
import torch


SIDE = 40
PATCH = 12
HOR = 2.6
CAND_BLOCKS = [(br, bc) for br in range(2, 8) for bc in range(2, 8)]


def local_topology():
    pts = np.array([(r, c) for r in range(PATCH) for c in range(PATCH)], dtype=float)
    ls, ld, lr = [], [], []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = float(np.linalg.norm(pts[i] - pts[j]))
            if d <= HOR:
                ls.append(i)
                ld.append(j)
                lr.append(d)
    center_idx = np.array([r * PATCH + c for r in range(4, 8) for c in range(4, 8)], dtype=np.int64)
    return np.array(ls), np.array(ld), np.array(lr), center_idx


def local_center_bond_mask(ls, ld):
    cset = set(range(4, 8))
    return np.array([(int(a) % PATCH in cset and int(a) // PATCH in cset and int(b) % PATCH in cset and int(b) // PATCH in cset) for a, b in zip(ls, ld)])


def load_scenes(data_dir):
    from pathlib import Path
    files = sorted(Path(data_dir).glob("scene_*.npz"))
    out = []
    for f in files:
        z = np.load(f)
        out.append({k: z[k] for k in z.files})
    return out


def prepare_scene(d):
    P, B, D = d["positions"], d["broken"], d["damage"]
    src, dst, rest = d["src"], d["dst"], d["rest"]
    vel = np.zeros_like(P)
    vel[1:-1] = (P[2:] - P[:-2]) / (2 * 0.12)
    vel[0], vel[-1] = P[1] - P[0], P[-1] - P[-2]
    node_dmg = np.zeros((P.shape[0], SIDE * SIDE), dtype=np.float32)
    deg = np.bincount(np.concatenate([src, dst]), minlength=SIDE * SIDE) + 1e-6
    for t in range(P.shape[0]):
        s = np.bincount(src, weights=D[t], minlength=SIDE * SIDE) + np.bincount(dst, weights=D[t], minlength=SIDE * SIDE)
        node_dmg[t] = s / deg
    cur_l = np.linalg.norm(P[:, dst] - P[:, src], axis=-1)
    stretch = (cur_l - rest[None, :]) / rest[None, :]
    src, dst = src, dst
    block_bonds, block_nodes = {}, {}
    for br in range(10):
        for bc in range(10):
            nodes = np.array([r * SIDE + c for r in range(br * 4, br * 4 + 4) for c in range(bc * 4, bc * 4 + 4)])
            block_nodes[(br, bc)] = nodes
            block_bonds[(br, bc)] = np.where(np.isin(src, nodes) & np.isin(dst, nodes))[0]
    return {"d": d, "P": P, "B": B, "D": D, "vel": vel, "node_dmg": node_dmg, "stretch": stretch, "cur_l": cur_l, "src": src, "dst": dst, "rest": rest, "block_bonds": block_bonds, "block_nodes": block_nodes}


def block_feature(s, t, br, bc):
    bi, nodes = s["block_bonds"][(br, bc)], s["block_nodes"][(br, bc)]
    P, vel, D, st = s["P"], s["vel"], s["D"], s["stretch"]
    stb = st[t, bi]
    return np.array([
        P[t, nodes, 0].mean() / 40.0, P[t, nodes, 1].mean() / 40.0,
        vel[t, nodes, 0].mean() / 5.0, vel[t, nodes, 1].mean() / 5.0,
        np.mean(np.abs(stb)) * 10 if len(stb) else 0,
        np.max(np.abs(stb)) * 10 if len(stb) else 0,
        D[t, bi].mean() * 5 if len(bi) else 0,
        np.mean(stb * stb) * 50 if len(stb) else 0,
        br / 10.0, bc / 10.0,
    ], dtype=np.float32)


class BondIndex:
    def __init__(self, s, ls, ld):
        self.ls, self.ld = ls, ld
        gmap = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(s["src"], s["dst"]))}
        self.maps = {}
        for br, bc in CAND_BLOCKS:
            r0, c0 = br * 4 - 4, bc * 4 - 4
            arr = []
            for a, b in zip(ls, ld):
                ra, ca = divmod(int(a), PATCH)
                rb, cb = divmod(int(b), PATCH)
                ga, gb = (r0 + ra) * SIDE + (c0 + ca), (r0 + rb) * SIDE + (c0 + cb)
                arr.append(gmap[(min(ga, gb), max(ga, gb))])
            self.maps[(br, bc)] = np.array(arr, dtype=np.int64)


def fine_sample(s, t, br, bc, bmap, ls, ld, lr, base_a, base_b, horizon=4):
    P, B, D, vel = s["P"], s["B"], s["D"], s["vel"]
    r0, c0 = br * 4 - 4, bc * 4 - 4
    nodes_local = np.array([(r0 + rr) * SIDE + (c0 + cc) for rr in range(PATCH) for cc in range(PATCH)])
    npos = P[t, nodes_local] - P[t, nodes_local].mean(0)
    nx = np.concatenate([npos, vel[t, nodes_local] / 5.0, s["node_dmg"][t, nodes_local, None], np.ones((PATCH * PATCH, 1), dtype=np.float32)], axis=-1).astype(np.float32)
    cur_l = s["cur_l"][t, bmap]
    st = s["stretch"][t, bmap]
    base_logit = base_a * st + base_b
    ex = np.stack([(~B[t, bmap]).astype(np.float32), cur_l / lr, st * 5.0, D[t, bmap], np.full(len(bmap), float(s["d"]["stiffness_scale"])), base_logit], axis=-1).astype(np.float32)
    y_new = (B[t + horizon, bmap] & ~B[t, bmap]).astype(np.float32)
    y_d = D[t + horizon, bmap].astype(np.float32)
    return nx, ex, y_new, y_d


def fit_strain_logistic(stretch, y, epochs=600):
    x = torch.tensor(stretch, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    a = torch.nn.Parameter(torch.tensor(20.0))
    b = torch.nn.Parameter(torch.tensor(-6.0))
    opt = torch.optim.Adam([a, b], lr=0.05)
    for _ in range(epochs):
        opt.zero_grad()
        p = torch.sigmoid(a * x + b)
        loss = -(y * torch.log(p + 1e-6) + (1 - y) * torch.log(1 - p + 1e-6)).mean()
        loss.backward(); opt.step()
    return float(a.item()), float(b.item())


def f1(y, p):
    a, b = np.asarray(y) > 0.5, np.asarray(p) > 0.5
    tp = int((a & b).sum())
    return 2 * tp / max(int(a.sum() + b.sum()), 1)


def pr_auc(y, s):
    y = (np.asarray(y) > 0.5).astype(float)
    order = np.argsort(-np.asarray(s))
    prec = np.cumsum(y[order]) / np.arange(1, len(y) + 1)
    rec = np.cumsum(y[order]) / max(y.sum(), 1)
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def best_threshold(y, s):
    best = (0.0, 0.5)
    for th in np.unique(np.quantile(s, np.linspace(0.001, 0.999, 300))):
        v = f1(y, np.asarray(s) >= th)
        if v > best[0]:
            best = (v, float(th))
    return best
