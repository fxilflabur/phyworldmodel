import itertools
import json
from pathlib import Path

import numpy as np


PAIRS = list(itertools.combinations(range(16), 2))
PAIR_LOOKUP = {p: i for i, p in enumerate(PAIRS)}
TRAIN_KS = (4, 6, 8, 12, 16)
UNSEEN_KS = (5, 10)
HORIZONS = (2, 4, 8, 16)
TOLS = (0.02, 0.05, 0.1)


def kmeans_groups(points, k, seed, iters=15):
    rng = np.random.default_rng(seed)
    first = int(rng.integers(0, len(points)))
    chosen = [first]
    for _ in range(k - 1):
        d = np.min(((points[:, None, :] - points[chosen][None, :, :]) ** 2).sum(-1), axis=1)
        chosen.append(int(np.argmax(d)))
    centers = points[chosen].copy()
    for _ in range(iters):
        d = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        labels = d.argmin(1)
        for j in range(k):
            m = labels == j
            if m.any():
                centers[j] = points[m].mean(0)
    for j in range(k):
        if not (labels == j).any():
            labels[int(np.argmax(d[:, j]))] = j
    return labels


def aggregate_scene(data, assignments, k):
    pos = data["positions"]
    vel = data["velocities"]
    mass = data["mass"]
    driver = data["driver_mask"]
    role = np.eye(4)[data["prior_role"]]
    conf = data["prior_conf"]
    T = pos.shape[0]
    out_p = np.zeros((T, 16, 3), dtype=np.float32)
    out_v = np.zeros((T, 16, 3), dtype=np.float32)
    out_m = np.zeros((T, 16, 1), dtype=np.float32)
    out_d = np.zeros((T, 16, 1), dtype=np.float32)
    out_role = np.zeros((T, 16, 4), dtype=np.float32)
    out_conf = np.zeros((T, 16, 1), dtype=np.float32)
    out_active = np.zeros((T, 16, 1), dtype=np.float32)
    out_shape = np.zeros((T, 16, 4), dtype=np.float32)
    base_shapes = data["shape"]
    for g in range(k):
        mask = assignments == g
        if not mask.any():
            continue
        w = mass[mask]
        wsum = float(w.sum())
        out_p[:, g] = (pos[:, mask] * w[None, :, None]).sum(1) / wsum
        out_v[:, g] = (vel[:, mask] * w[None, :, None]).sum(1) / wsum
        out_m[:, g, 0] = wsum
        out_d[:, g, 0] = driver[mask].mean()
        out_role[:, g] = role[mask].mean(0)
        out_conf[:, g, 0] = conf[mask].mean()
        out_active[:, g, 0] = 1.0
        if k < 16:
            out_shape[:, g, 3] = 1.0
        else:
            out_shape[:, g, int(base_shapes[mask][0])] = 1.0

    es, ed = data["edge_src"], data["edge_dst"]
    ek = data["edge_kind"]
    e_stiff = data["edge_stiffness"]
    e_damp = data["edge_damping"]
    rest_base = np.linalg.norm(pos[0, es] - pos[0, ed], axis=-1)
    active = np.zeros(len(PAIRS), dtype=np.float32)
    types = np.zeros((len(PAIRS), 3), dtype=np.float32)
    stiff = np.zeros(len(PAIRS), dtype=np.float32)
    damp = np.zeros(len(PAIRS), dtype=np.float32)
    rest = np.zeros(len(PAIRS), dtype=np.float32)
    pair_members = [[] for _ in range(len(PAIRS))]
    for i in range(len(es)):
        ga, gb = int(assignments[es[i]]), int(assignments[ed[i]])
        if ga == gb:
            continue
        key = (min(ga, gb), max(ga, gb))
        if key in PAIR_LOOKUP:
            pair_members[PAIR_LOOKUP[key]].append(i)
    for pidx, members in enumerate(pair_members):
        if not members:
            continue
        m = np.array(members)
        active[pidx] = 1.0
        types[pidx] = np.eye(3)[ek[m]].mean(0)
        stiff[pidx] = e_stiff[m].sum()
        damp[pidx] = e_damp[m].sum()
        rest[pidx] = float(rest_base[m].mean())

    cur_len = np.zeros((T, len(PAIRS)), dtype=np.float32)
    for pidx, (ga, gb) in enumerate(PAIRS):
        if active[pidx] > 0:
            cur_len[:, pidx] = np.linalg.norm(out_p[:, ga] - out_p[:, gb], axis=-1)
    strain = (cur_len - rest[None, :]) / np.maximum(rest[None, :], 1e-4) * active[None, :]
    ex = np.concatenate([
        np.broadcast_to(active, (T, len(PAIRS)))[:, :, None],
        np.broadcast_to(types, (T, len(PAIRS), 3)),
        np.broadcast_to(np.log1p(stiff), (T, len(PAIRS)))[:, :, None],
        np.broadcast_to(np.log1p(damp), (T, len(PAIRS)))[:, :, None],
        np.broadcast_to(rest, (T, len(PAIRS)))[:, :, None],
        cur_len[:, :, None],
        strain[:, :, None],
    ], axis=-1).astype(np.float32)
    return out_p, out_v, out_m, out_d, out_role, out_conf, out_active, ex, strain, out_shape


def build_dataset(data_dir, manifest_path, out_path):
    data_dir = Path(data_dir)
    manifest = json.loads(Path(manifest_path).read_text())
    windows = {"train": [], "val": [], "test_id": [], "test_unseen_scale": [], "test_ood_topology": []}

    for spec in manifest:
        sid = spec["scene_id"]
        topo = spec["topology"]
        fpath = data_dir / f"scene_{sid}.npz"
        if not fpath.exists():
            continue
        data = dict(np.load(fpath))
        mass_sum = float(data["mass"].sum())
        is_ood_topo = topo == "ring"
        for k in TRAIN_KS + UNSEEN_KS:
            assignments = kmeans_groups(data["positions"][0], k, seed=1000 + sid + k)
            p, v, m, d, rd, cf, act, ex, _, shp = aggregate_scene(data, assignments, k)
            for hi, h in enumerate(HORIZONS):
                dt_s = h / 30.0
                for t in range(1, 60 - 16, 4):
                    tol = TOLS[(t + k + hi + sid) % len(TOLS)]
                    pos = p[t]
                    vel = v[t]
                    action_delta = np.zeros((16, 3), dtype=np.float32)
                    for g in range(k):
                        mask = assignments == g
                        if mask.any():
                            dm = data["driver_mask"][mask]
                            disp = (data["positions"][t + h, mask] - data["positions"][t, mask]) * dm[:, None]
                            action_delta[g] = disp.sum(0) / max(dm.sum(), 1.0) * (dm.mean() > 0)
                    nx = np.concatenate([
                        pos, vel, m[t] / mass_sum, d[t], rd[t], cf[t], act[t], action_delta, shp[t],
                    ], axis=-1)
                    gx = np.array([dt_s / 0.5, k / 16.0, tol * 20.0], dtype=np.float32)
                    target_strain = ex[t + h, :, 8]
                    item = (nx, ex[t], gx, p[t + h], v[t + h], target_strain, act[:, 0], ex[t, :, 0], tol, k, dt_s)
                    if is_ood_topo:
                        windows["test_ood_topology"].append(item)
                    elif k in UNSEEN_KS:
                        windows["test_unseen_scale"].append(item)
                    else:
                        r = sid % 5
                        split = "val" if r == 0 else "test_id" if r == 1 else "train"
                        windows[split].append(item)

    arrays = {}
    for split, items in windows.items():
        if not items:
            raise RuntimeError(f"Empty split {split}")
        nx, ex, gx, yp, yv, ys, an, ea, tol, k, dts = [np.asarray(x) for x in zip(*items)]
        arrays[f"{split}_nx"] = nx.astype(np.float32)
        arrays[f"{split}_ex"] = ex.astype(np.float32)
        arrays[f"{split}_gx"] = gx.astype(np.float32)
        arrays[f"{split}_yp"] = yp.astype(np.float32)
        arrays[f"{split}_yv"] = yv.astype(np.float32)
        arrays[f"{split}_ys"] = ys.astype(np.float32)
        arrays[f"{split}_active"] = an.astype(np.float32)
        arrays[f"{split}_edge_active"] = ea.astype(np.float32)
        arrays[f"{split}_tol"] = np.asarray(tol, dtype=np.float32)
        arrays[f"{split}_k"] = np.asarray(k, dtype=np.int64)
        arrays[f"{split}_dt"] = np.asarray(dts, dtype=np.float32)
    np.savez_compressed(out_path, **arrays)
    counts = {s: len(windows[s]) for s in windows}
    print("DATASET_COUNTS", json.dumps(counts), flush=True)
    return counts


if __name__ == "__main__":
    import sys
    build_dataset(sys.argv[1], sys.argv[2], sys.argv[3])
