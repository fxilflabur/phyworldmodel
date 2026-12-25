import argparse
from pathlib import Path

import numpy as np


SIDE = 40
HOR = 2.6
PATCH = 12
CAND_BLOCKS = [(br, bc) for br in range(2, 8) for bc in range(2, 8)]


def local_topology():
    pts = np.array([(r, c) for r in range(PATCH) for c in range(PATCH)], dtype=float)
    ls, ld, lr = [], [], []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dist = float(np.linalg.norm(pts[i] - pts[j]))
            if dist <= HOR:
                ls.append(i)
                ld.append(j)
                lr.append(dist)
    center_idx = np.array([r * PATCH + c for r in range(4, 8) for c in range(4, 8)], dtype=np.int64)
    return np.array(ls), np.array(ld), np.array(lr), center_idx


def main(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(data_dir.glob("scene_*.npz"))
    samples = []
    for f in files:
        z = np.load(f)
        samples.append({k: z[k] for k in z.files})
    first = samples[0]
    src, dst, rest = first["src"], first["dst"], first["rest"]
    nb = len(rest)
    bond_degree = np.bincount(np.concatenate([src, dst]), minlength=SIDE * SIDE) + 1e-6
    gmap = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(src, dst))}
    ls, ld, lr, center_idx = local_topology()
    L = len(ls)

    block_bonds = {}
    for br in range(10):
        for bc in range(10):
            nodes = np.array([r * SIDE + c for r in range(br * 4, br * 4 + 4) for c in range(bc * 4, bc * 4 + 4)])
            mask = np.isin(src, nodes) & np.isin(dst, nodes)
            block_bonds[(br, bc)] = np.where(mask)[0]
    block_nodes = {(br, bc): np.array([r * SIDE + c for r in range(br * 4, br * 4 + 4) for c in range(bc * 4, bc * 4 + 4)]) for br in range(10) for bc in range(10)}

    block_bond_maps = {}
    for br, bc in CAND_BLOCKS:
        r0, c0 = br * 4 - 4, bc * 4 - 4
        mapping = []
        for a, b in zip(ls, ld):
            ra, ca = divmod(int(a), PATCH)
            rb, cb = divmod(int(b), PATCH)
            ga, gb = (r0 + ra) * SIDE + (c0 + ca), (r0 + rb) * SIDE + (c0 + cb)
            mapping.append(gmap[(min(ga, gb), max(ga, gb))])
        block_bond_maps[(br, bc)] = np.array(mapping, dtype=np.int64)

    risk = [[], [], []]
    coarse = [[], [], [], []]
    fine = [[], [], [], [], [], [], []]
    ev_seq, ev_y, ev_scene = [], [], []
    full_event_tokens = []
    rng = np.random.default_rng(99)

    for si, d in enumerate(samples):
        P, B, D = d["positions"], d["broken"], d["damage"]
        init_cut = d["init_cut"]
        T = P.shape[0]
        vel = np.zeros_like(P)
        vel[1:-1] = (P[2:] - P[:-2]) / (2 * 0.12)
        vel[0], vel[-1] = P[1] - P[0], P[-1] - P[-2]
        node_dmg = np.zeros((T, SIDE * SIDE), dtype=np.float32)
        for t in range(T):
            ssum = np.bincount(src, weights=D[t], minlength=SIDE * SIDE) + np.bincount(dst, weights=D[t], minlength=SIDE * SIDE)
            node_dmg[t] = ssum / bond_degree
        cur_all_len = np.linalg.norm(P[:, dst] - P[:, src], axis=-1)
        stretch_all = (cur_all_len - rest[None, :]) / rest[None, :]

        for t in range(2, 56, 2):
            h = min(6, T - 1 - t)
            if h < 2:
                continue
            future_new = B[t + h] & ~B[t] & ~init_cut
            for br, bc in CAND_BLOCKS:
                bi = block_bonds[(br, bc)]
                nodes = block_nodes[(br, bc)]
                st = stretch_all[t, bi]
                feat = np.array([
                    P[t, nodes, 0].mean() / 40.0, P[t, nodes, 1].mean() / 40.0,
                    vel[t, nodes, 0].mean() / 5.0, vel[t, nodes, 1].mean() / 5.0,
                    np.mean(np.abs(st)) * 10, np.max(np.abs(st)) * 10 if len(st) else 0,
                    D[t, bi].mean() * 5, np.mean(st * st) * 50 if len(st) else 0, br / 10.0, bc / 10.0,
                ], dtype=np.float32)
                local_new = future_new[bi]
                risk[0].append(feat)
                risk[1].append(float(local_new.any()))
                risk[2].append([si, t, br * 10 + bc, int(local_new.sum()), int(future_new.sum())])

        for t in range(2, 56, 4):
            h = 4
            nx = np.zeros((100, 7), dtype=np.float32)
            yp = np.zeros((100, 2), dtype=np.float32)
            yv = np.zeros((100, 2), dtype=np.float32)
            for br in range(10):
                for bc in range(10):
                    gi = br * 10 + bc
                    bi, nodes = block_bonds[(br, bc)], block_nodes[(br, bc)]
                    st = stretch_all[t, bi]
                    nx[gi] = [P[t, nodes, 0].mean() / 40.0, P[t, nodes, 1].mean() / 40.0, vel[t, nodes, 0].mean() / 5.0, vel[t, nodes, 1].mean() / 5.0, np.mean(np.abs(st)) * 10, D[t, bi].mean() * 5, np.mean(st * st) * 20]
                    yp[gi] = P[t + h, nodes].mean(0) / 40.0
                    yv[gi] = vel[t + h, nodes].mean(0) / 5.0
            coarse[0].append(nx)
            coarse[1].append(yp)
            coarse[2].append(yv)
            coarse[3].append([si, t, h])

        for t in range(2, 52, 2):
            h = 4
            for ci in rng.choice(len(CAND_BLOCKS), size=4, replace=False):
                br, bc = CAND_BLOCKS[ci]
                r0, c0 = br * 4 - 4, bc * 4 - 4
                bmap = block_bond_maps[(br, bc)]
                nodes_local = np.array([(r0 + rr) * SIDE + (c0 + cc) for rr in range(PATCH) for cc in range(PATCH)])
                center_nodes = nodes_local[center_idx]
                npos = P[t, nodes_local] - P[t, nodes_local].mean(0)
                nvel = vel[t, nodes_local] / 5.0
                nx = np.concatenate([npos, nvel, node_dmg[t, nodes_local, None], np.ones((PATCH * PATCH, 1), dtype=np.float32)], axis=-1).astype(np.float32)
                cur_l = cur_all_len[t, bmap]
                ex = np.stack([(~B[t, bmap]).astype(np.float32), cur_l / lr, stretch_all[t, bmap] * 5.0, D[t, bmap], np.full(L, float(d["stiffness_scale"]))], axis=-1).astype(np.float32)
                fine[0].append(nx)
                fine[1].append(ex)
                fine[2].append((P[t + h, center_nodes] - P[t, nodes_local].mean(0)).astype(np.float32))
                fine[3].append(vel[t + h, center_nodes] / 5.0)
                fine[4].append((B[t + h, bmap] & ~B[t, bmap]).astype(np.float32))
                fine[5].append(D[t + h, bmap].astype(np.float32))
                fine[6].append([si, t, h, br * 10 + bc])

        tokens = []
        for t in range(1, T):
            new_mask = B[t] & ~B[t - 1] & ~init_cut
            nbreak = int(new_mask.sum())
            st = np.abs(stretch_all[t])
            active = ~B[t]
            ms = float(st[active].mean()) if active.any() else 0.0
            type_vec = [1.0, 0.0] if nbreak > 0 else [0.0, 1.0]
            if nbreak > 0:
                b_ids = np.where(new_mask)[0]
                mx = float(0.5 * (first["x0"][src[b_ids], 0] + first["x0"][dst[b_ids], 0]).mean() / SIDE)
                my = float(0.5 * (first["x0"][src[b_ids], 1] + first["x0"][dst[b_ids], 1]).mean() / SIDE)
            else:
                mx, my = 0.0, 0.0
            payload = [np.log1p(nbreak) / 5.0, float(B[t].sum()) / nb, float(D[t].mean()) * 3.0, ms * 10.0, mx, my]
            tokens.append(type_vec + payload)
        tokens = np.array(tokens, dtype=np.float32)
        full_event_tokens.append(tokens)
        for start in range(0, len(tokens) - 16, 4):
            ev_seq.append(tokens[start:start + 16])
            ev_y.append(tokens[start + 16])
            ev_scene.append(si)

    out = {}
    specs = [
        ("risk", ["x", "y", "meta"]),
        ("coarse", ["x", "yp", "yv", "meta"]),
        ("fine", ["x", "ex", "yp", "yv", "yb", "yd", "meta"]),
    ]
    for prefix, keys in specs:
        vals = [np.asarray(a) for a in (risk if prefix == "risk" else coarse if prefix == "coarse" else fine)]
        meta = vals[-1]
        for sp, mask in [("tr", meta[:, 0] < 64), ("va", (meta[:, 0] >= 64) & (meta[:, 0] < 80)), ("te", meta[:, 0] >= 80)]:
            for key, arr in zip(keys, vals):
                out[f"{sp}_{prefix}_{key}"] = arr[mask]

    ev_seq, ev_y, ev_scene = np.asarray(ev_seq), np.asarray(ev_y), np.asarray(ev_scene)
    for sp, mask in [("tr", ev_scene < 64), ("va", (ev_scene >= 64) & (ev_scene < 80)), ("te", ev_scene >= 80)]:
        out[f"{sp}_ev_seq"] = ev_seq[mask]
        out[f"{sp}_ev_y"] = ev_y[mask]
    out["ev_full_tokens"] = np.asarray(full_event_tokens)
    np.savez_compressed(out_dir / "amd_datasets.npz", **out)
    print("BUILT_AMD_DATASETS", {k: v.shape for k, v in out.items() if k.endswith("_x") or k.endswith("_seq")}, flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1], sys.argv[2])
