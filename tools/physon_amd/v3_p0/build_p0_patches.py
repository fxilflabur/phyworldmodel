"""Build shared P0 patch dataset (FP16) from leak-free 1,024-scene data_v4 using 24 CPU workers.

Splits (strict scene-level isolation):
  - train (scenes   0..715, 716 scenes): 8 timesteps x 6 deterministic random blocks = 34,368 patches
  - val   (scenes 716..869, 154 scenes): 8 timesteps x ALL 36 blocks (zero sampling bias!) = 44,352 patches (1,232 clusters)
  - test  (scenes 870..1023, 154 scenes): 8 timesteps x ALL 36 blocks (zero sampling bias!) = 44,352 patches (1,232 clusters)

Replaces the useless constant `stiffness_scale` with local normalized bond rest length `rest / 2.6`,
and stores hidden `oracle = [b_crit*10, (stretch - b_crit)*10, b_stiff]` strictly for the Oracle arm!
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

SIDE = 40
PATCH = 12
HOR = 2.6
CAND_BLOCKS = [(br, bc) for br in range(2, 8) for bc in range(2, 8)]
EVAL_TIMES = (6, 12, 18, 24, 30, 36, 42, 48)
HORIZON = 4
TRAIN_END = 716
VAL_END = 870


def local_topology():
    pts = np.array([(r, c) for r in range(PATCH) for c in range(PATCH)], dtype=np.float64)
    ls, ld, lr = [], [], []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = float(np.linalg.norm(pts[i] - pts[j]))
            if d <= HOR:
                ls.append(i)
                ld.append(j)
                lr.append(d)
    ls = np.asarray(ls, dtype=np.int64)
    ld = np.asarray(ld, dtype=np.int64)
    lr = np.asarray(lr, dtype=np.float32)
    cset = set(range(4, 8))
    center_bond_mask = np.array(
        [(int(a) % PATCH in cset and int(a) // PATCH in cset and int(b) % PATCH in cset and int(b) // PATCH in cset) for a, b in zip(ls, ld)],
        dtype=bool,
    )
    return ls, ld, lr, center_bond_mask


def build_block_maps(src, dst, ls, ld):
    gmap = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(src, dst))}
    bmaps = {}
    nmaps = {}
    for br, bc in CAND_BLOCKS:
        r0, c0 = br * 4 - 4, bc * 4 - 4
        nmaps[(br, bc)] = np.array([(r0 + rr) * SIDE + (c0 + cc) for rr in range(PATCH) for cc in range(PATCH)], dtype=np.int64)
        arr = []
        for a, b in zip(ls, ld):
            ra, ca = divmod(int(a), PATCH)
            rb, cb = divmod(int(b), PATCH)
            ga, gb = (r0 + ra) * SIDE + (c0 + ca), (r0 + rb) * SIDE + (c0 + cb)
            arr.append(gmap[(min(ga, gb), max(ga, gb))])
        bmaps[(br, bc)] = np.asarray(arr, dtype=np.int64)
    return bmaps, nmaps


_G = {}


def _init_worker(src, dst, rest, ls, ld, lr, bmaps, nmaps):
    _G["src"] = src
    _G["dst"] = dst
    _G["rest"] = rest
    _G["ls"] = ls
    _G["ld"] = ld
    _G["lr"] = lr
    _G["bmaps"] = bmaps
    _G["nmaps"] = nmaps
    _G["deg"] = (np.bincount(np.concatenate([src, dst]), minlength=SIDE * SIDE) + 1e-6).astype(np.float32)


def _process_scene(path_str: str):
    z = np.load(path_str)
    sid = int(z["scene_id"])
    P = z["positions"].astype(np.float32)
    B = z["broken"]
    D = z["damage"].astype(np.float32)
    b_crit = z["b_crit"].astype(np.float32)
    b_stiff = z["b_stiff"].astype(np.float32)
    src, dst, rest, deg = _G["src"], _G["dst"], _G["rest"], _G["deg"]
    lr, bmaps, nmaps = _G["lr"], _G["bmaps"], _G["nmaps"]

    vel = np.zeros_like(P)
    vel[1:-1] = (P[2:] - P[:-2]) / (2.0 * 0.12)
    vel[0], vel[-1] = P[1] - P[0], P[-1] - P[-2]

    # Only compute needed timesteps!
    T_need = sorted(set(EVAL_TIMES))
    node_dmg = {}
    cur_l_t = {}
    stretch_t = {}
    for t in T_need:
        s_acc = np.bincount(src, weights=D[t], minlength=SIDE * SIDE) + np.bincount(dst, weights=D[t], minlength=SIDE * SIDE)
        node_dmg[t] = (s_acc / deg).astype(np.float32)
        cl = np.linalg.norm(P[t, dst] - P[t, src], axis=-1)
        cur_l_t[t] = cl.astype(np.float32)
        stretch_t[t] = ((cl - rest) / rest).astype(np.float32)

    is_train = sid < TRAIN_END
    rng = np.random.default_rng(77000 + sid)
    nxs, exs, orcs, yns, yds, metas = [], [], [], [], [], []
    # Also return active train stretch + y_new for fitting L0 baseline cleanly on train split!
    st_fit, y_fit = [], []

    for t in T_need:
        if is_train:
            chosen_idx = rng.choice(len(CAND_BLOCKS), size=6, replace=False)
            blocks = [CAND_BLOCKS[ci] for ci in chosen_idx]
        else:
            blocks = CAND_BLOCKS
        for br, bc in blocks:
            bmap = bmaps[(br, bc)]
            nodes_local = nmaps[(br, bc)]
            npos = P[t, nodes_local] - P[t, nodes_local].mean(0, keepdims=True)
            nx = np.concatenate(
                [npos, vel[t, nodes_local] / 5.0, node_dmg[t][nodes_local, None], np.ones((PATCH * PATCH, 1), dtype=np.float32)],
                axis=-1,
            ).astype(np.float16)

            act = (~B[t, bmap]).astype(np.float32)
            cl = cur_l_t[t][bmap]
            st = stretch_t[t][bmap]
            dmg = D[t, bmap]
            # Channel 5 placeholder (0.0); filled with L0 base_logit after fitting on all 716 train scenes!
            ex = np.stack([act, cl / lr, st * 5.0, dmg, lr / HOR, np.zeros_like(act)], axis=-1).astype(np.float16)
            bc_loc = b_crit[bmap]
            bs_loc = b_stiff[bmap]
            orc = np.stack([bc_loc * 10.0, (st - bc_loc) * 10.0, bs_loc], axis=-1).astype(np.float16)
            yn = (B[t + HORIZON, bmap] & ~B[t, bmap]).astype(np.uint8)
            yd = D[t + HORIZON, bmap].astype(np.float16)

            nxs.append(nx); exs.append(ex); orcs.append(orc); yns.append(yn); yds.append(yd)
            metas.append([sid, t, br * 10 + bc])
            if is_train:
                m_act = ~B[t, bmap]
                st_fit.append(st[m_act].astype(np.float32))
                y_fit.append(yn[m_act].astype(np.float32))

    split = "train" if sid < TRAIN_END else ("val" if sid < VAL_END else "test")
    return (
        split,
        np.stack(nxs), np.stack(exs), np.stack(orcs), np.stack(yns), np.stack(yds),
        np.asarray(metas, dtype=np.int32),
        np.concatenate(st_fit) if st_fit else None,
        np.concatenate(y_fit) if y_fit else None,
    )


def fit_l0_strain_logistic_gpu(st_np: np.ndarray, y_np: np.ndarray):
    """Exact unweighted MLE logistic regression on strain ONLY (train active bonds)."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Subsample up to 4M active bonds deterministically if huge for fast exact MLE
    if len(st_np) > 4_000_000:
        rng = np.random.default_rng(2026)
        idx = rng.choice(len(st_np), size=4_000_000, replace=False)
        st_np, y_np = st_np[idx], y_np[idx]
    x = torch.from_numpy(st_np).to(dev)
    y = torch.from_numpy(y_np).to(dev)
    a = torch.nn.Parameter(torch.tensor(25.0, device=dev))
    b = torch.nn.Parameter(torch.tensor(-6.0, device=dev))
    opt = torch.optim.LBFGS([a, b], lr=1.0, max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(a * x + b, y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(a.item()), float(b.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.perf_counter()
    data_dir = Path(args.data_dir)
    files = sorted(data_dir.glob("scene_*.npz"))
    z0 = np.load(files[0])
    src, dst, rest = z0["src"], z0["dst"], z0["rest"]
    ls, ld, lr, center_bond_mask = local_topology()
    bmaps, nmaps = build_block_maps(src, dst, ls, ld)

    buckets = {sp: [[] for _ in range(6)] for sp in ("train", "val", "test")}
    st_fits, y_fits = [], []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(src, dst, rest, ls, ld, lr, bmaps, nmaps),
    ) as pool:
        for res in pool.map(_process_scene, [str(f) for f in files]):
            sp, nx, ex, orc, yn, yd, meta, sf, yf = res
            for i, arr in enumerate((nx, ex, orc, yn, yd, meta)):
                buckets[sp][i].append(arr)
            if sf is not None:
                st_fits.append(sf); y_fits.append(yf)

    base_a, base_b = fit_l0_strain_logistic_gpu(np.concatenate(st_fits), np.concatenate(y_fits))
    print(f"FITTED_L0_STRAIN_LOGISTIC: a={base_a:.5f} b={base_b:.5f}", flush=True)

    pack = dict(
        ls=torch.from_numpy(ls),
        ld=torch.from_numpy(ld),
        lr=torch.from_numpy(lr),
        center_bond_mask=torch.from_numpy(center_bond_mask),
        base_a=base_a,
        base_b=base_b,
    )
    meta_summary = dict(base_a=round(base_a, 5), base_b=round(base_b, 5), splits={})
    seen_sets = {}
    for sp in ("train", "val", "test"):
        nx = np.concatenate(buckets[sp][0], axis=0)
        ex = np.concatenate(buckets[sp][1], axis=0)
        orc = np.concatenate(buckets[sp][2], axis=0)
        yn = np.concatenate(buckets[sp][3], axis=0)
        yd = np.concatenate(buckets[sp][4], axis=0)
        meta = np.concatenate(buckets[sp][5], axis=0)
        # Fill channel 5 with exact L0 base_logit from train-fitted (base_a, base_b)!
        st_raw = ex[:, :, 2].astype(np.float32) / 5.0
        ex[:, :, 5] = np.clip(base_a * st_raw + base_b, -30.0, 30.0).astype(np.float16)

        assert np.isfinite(nx).all() and np.isfinite(ex).all() and np.isfinite(orc).all()
        seen_sets[sp] = set(int(x) for x in np.unique(meta[:, 0]))
        act_c = (ex[:, :, 0] > 0.5) & center_bond_mask[None, :]
        pos_rate = float(yn[act_c].mean())
        n_clusters = len({(int(m[0]), int(m[1])) for m in meta})
        meta_summary["splits"][sp] = dict(
            patches=int(len(nx)),
            scenes=len(seen_sets[sp]),
            clusters=n_clusters,
            center_active_bonds=int(act_c.sum()),
            center_pos_rate=round(pos_rate, 6),
        )
        for k, a in (("nx", nx), ("ex", ex), ("orc", orc), ("yn", yn), ("yd", yd), ("meta", meta)):
            pack[f"{sp}_{k}"] = torch.from_numpy(a)

    # Strict scene-disjoint assertion!
    assert seen_sets["train"].isdisjoint(seen_sets["val"])
    assert seen_sets["train"].isdisjoint(seen_sets["test"])
    assert seen_sets["val"].isdisjoint(seen_sets["test"])

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pack, out_p)
    meta_summary["file_mb"] = round(out_p.stat().st_size / (1024 * 1024), 1)
    meta_summary["wall_s"] = round(time.perf_counter() - t0, 2)
    (out_p.parent / "p0_patches_meta.json").write_text(json.dumps(meta_summary, indent=2) + "\n", encoding="utf-8")
    print("P0_PATCHES_DONE:", json.dumps(meta_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
