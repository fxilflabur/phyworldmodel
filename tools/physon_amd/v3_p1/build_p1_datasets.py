"""Build shared P1-A (fine fracture + paired material) and P1-B (event sequence) datasets from leak-free data_v4.

Single fast 24-worker scan over all 1,024 data_v4 scenes + 32 paired counterfactual pairs:
  1) `p1_fine_patches.pt`:
     - Exact same 716/154/154 splits & 1,232 val/test (scene, t) clusters as P0 (100% paired bootstrap compatible!)
     - `nx`: [N, 144, 8] FP16 = [npos_x, npos_y, vel_x/5, vel_y/5, node_dmg, node_dmg_rate4, node_speed, node_broken_frac]
     - `ex`: [N, 1272, 20] FP16 =
         0:active, 1:cur_l/rest, 2:stretch*5, 3:D[t], 4:rest/2.6, 5:base_logit,
         6:d_rate4*5, 7:d_rate1*10, 8:st_rate4*5, 9:st_rate1*10, 10:st_max*5,
         11:v_open, 12:v_shear, 13:eps_proj*10, 14:deps_proj*10,
         15:phase_now, 16:cos2th, 17:sin2th, 18:in_hold, 19:strain_rate*10
     - `orc`: [N, 1272, 3] FP16 = [b_crit*10, (stretch - b_crit)*10, b_stiff]
     - `y_step`: [N, 1272] uint8 in {0, 1, 2, 3, 4} (exact first-break step in t+1..t+4, 0=survived)
     - `yd`: [N, 1272] FP16 = D[t+4]
     - `d4`: exact precomputed D4 dihedral group gather indices (node_gather[8,144], edge_gather[8,1272], R[8,2,2], nematic_sign[8,2])
  2) `p1_paired_mat_patches.pt`:
     - 32 same-geometry / different-material pairs (64 scenes) x 4 timesteps (12, 24, 36, 48) x 36 blocks
       for online material belief divergence evaluation!
  3) `p1_events.pt`:
     - All 1,024 scenes x 64 transition steps (t=1..64):
       state_tok [1024, 64, 8] + clock_tok [1024, 64, 9] + raw_nbreak [1024, 64] + in_hold [1024, 64]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

SIDE = 40
PATCH = 12
HOR = 2.6
CAND_BLOCKS = [(br, bc) for br in range(2, 8) for bc in range(2, 8)]
EVAL_TIMES = (6, 12, 18, 24, 30, 36, 42, 48)
PAIRED_TIMES = (12, 24, 36, 48)
HORIZON = 4
TRAIN_END = 716
VAL_END = 870

D4_MATS = np.array(
    [
        [[1, 0], [0, 1]],     # id
        [[0, -1], [1, 0]],    # rot90
        [[-1, 0], [0, -1]],   # rot180
        [[0, 1], [-1, 0]],    # rot270
        [[1, 0], [0, -1]],    # flip_y
        [[-1, 0], [0, 1]],    # flip_x
        [[0, 1], [1, 0]],     # diag
        [[0, -1], [-1, 0]],   # anti-diag
    ],
    dtype=np.float32,
)
# Exact analytical sign multipliers for nematic double-angle (cos 2theta, sin 2theta) under D4
D4_NEMATIC_SIGN = np.array(
    [
        [1.0, 1.0],
        [-1.0, -1.0],
        [1.0, 1.0],
        [-1.0, -1.0],
        [1.0, -1.0],
        [1.0, -1.0],
        [-1.0, 1.0],
        [-1.0, 1.0],
    ],
    dtype=np.float32,
)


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


def build_d4_tables(ls, ld, lr, center_bond_mask):
    """Build and strictly self-verify exact D4 node & edge gather permutations on the 12x12 grid."""
    emap = {(int(a), int(b)): idx for idx, (a, b) in enumerate(zip(ls, ld))}
    node_gather = np.zeros((8, PATCH * PATCH), dtype=np.int64)
    edge_gather = np.zeros((8, len(ls)), dtype=np.int64)
    mid = 0.5 * (PATCH - 1)  # 5.5

    for g in range(8):
        R = D4_MATS[g]
        Rt = R.T
        for r_new in range(PATCH):
            for c_new in range(PATCH):
                q = np.array([r_new - mid, c_new - mid], dtype=np.float32)
                p = Rt @ q
                r_old = int(round(float(p[0] + mid)))
                c_old = int(round(float(p[1] + mid)))
                assert 0 <= r_old < PATCH and 0 <= c_old < PATCH
                node_gather[g, r_new * PATCH + c_new] = r_old * PATCH + c_old
        assert len(set(node_gather[g].tolist())) == PATCH * PATCH

        for e_new, (a_new, b_new) in enumerate(zip(ls, ld)):
            ao = int(node_gather[g, a_new])
            bo = int(node_gather[g, b_new])
            e_old = emap[(min(ao, bo), max(ao, bo))]
            edge_gather[g, e_new] = e_old
            assert abs(float(lr[e_old] - lr[e_new])) < 1e-6
        assert len(set(edge_gather[g].tolist())) == len(ls)
        assert np.array_equal(center_bond_mask[edge_gather[g]], center_bond_mask)

        # Verify analytical D4_NEMATIC_SIGN numerically on random unit vectors!
        rng = np.random.default_rng(100 + g)
        ang = rng.uniform(-math.pi, math.pi, size=64)
        u = np.stack([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)
        c2, s2 = u[:, 0] ** 2 - u[:, 1] ** 2, 2.0 * u[:, 0] * u[:, 1]
        ur = u @ R.T
        c2_r, s2_r = ur[:, 0] ** 2 - ur[:, 1] ** 2, 2.0 * ur[:, 0] * ur[:, 1]
        assert np.allclose(c2_r, c2 * D4_NEMATIC_SIGN[g, 0], atol=1e-5)
        assert np.allclose(s2_r, s2 * D4_NEMATIC_SIGN[g, 1], atol=1e-5)

    return dict(
        node_gather=torch.from_numpy(node_gather),
        edge_gather=torch.from_numpy(edge_gather),
        R=torch.from_numpy(D4_MATS),
        nematic_sign=torch.from_numpy(D4_NEMATIC_SIGN),
    )


def build_block_maps(src, dst, ls, ld):
    gmap = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(src, dst))}
    bmaps, nmaps = {}, {}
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


def deformation_matrix(load_mode: int, load_angle: float) -> np.ndarray:
    if load_mode == 0:
        return np.array([[1.0, 0.0], [0.0, -0.2]], dtype=np.float32)
    if load_mode == 1:
        return np.array([[-0.2, 0.0], [0.0, 1.0]], dtype=np.float32)
    if load_mode == 2:
        return np.array([[0.82, 0.0], [0.0, 0.82]], dtype=np.float32)
    c, s = math.cos(load_angle), math.sin(load_angle)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    D = np.array([[1.0, 0.0], [0.0, -0.2]], dtype=np.float32)
    return (R @ D @ R.T).astype(np.float32)


_G = {}


def _init_worker(src, dst, rest, x0, ls, ld, lr, bmaps, nmaps):
    _G["src"] = src
    _G["dst"] = dst
    _G["rest"] = rest
    _G["x0"] = x0.astype(np.float32)
    _G["mid_x0"] = 0.5 * (x0[src] + x0[dst]).astype(np.float32)
    _G["ls"] = ls
    _G["ld"] = ld
    _G["lr"] = lr
    _G["bmaps"] = bmaps
    _G["nmaps"] = nmaps
    _G["deg"] = (np.bincount(np.concatenate([src, dst]), minlength=SIDE * SIDE) + 1e-6).astype(np.float32)


def _extract_patches_from_scene(z, times, sid: int, sample_train_blocks: bool):
    P = z["positions"].astype(np.float32)  # [65, 1600, 2]
    B = z["broken"]                        # [65, 15130] bool
    D = z["damage"].astype(np.float32)     # [65, 15130]
    b_crit = z["b_crit"].astype(np.float32)
    b_stiff = z["b_stiff"].astype(np.float32)
    load_mode = int(z["load_mode"])
    load_angle = float(z["load_angle"]) if "load_angle" in z else 0.0
    strain_rate = float(z["strain_rate"])
    ramp_time = float(z["ramp_time"])
    A = deformation_matrix(load_mode, load_angle)  # [2, 2]

    src, dst, rest, deg = _G["src"], _G["dst"], _G["rest"], _G["deg"]
    lr, bmaps, nmaps = _G["lr"], _G["bmaps"], _G["nmaps"]

    # STRICTLY CAUSAL backward velocity (fixes v0.1/v0.2 central-diff P[t+1] lookahead leak!):
    vel = np.zeros_like(P)
    vel[1:] = (P[1:] - P[:-1]) / 0.12
    node_speed_all = np.linalg.norm(vel, axis=-1) / 5.0  # [65, 1600]

    # Compute exact causal stretch history [0..max_t] for st_max, st_rate1, st_rate4!
    max_t = max(times)
    dx_all = P[: max_t + 1, dst] - P[: max_t + 1, src]  # [max_t+1, nb, 2]
    cl_all = np.linalg.norm(dx_all, axis=-1).clip(min=1e-6)
    st_all = (cl_all - rest[None, :]) / rest[None, :]
    st_cummax = np.maximum.accumulate(st_all, axis=0)  # strictly causal max_{tau <= t} stretch!

    rng = np.random.default_rng(77000 + sid)
    nxs, exs, orcs, ysteps, yds, metas = [], [], [], [], [], []
    st_fit, y_fit = [], []

    for t in times:
        # Node scalars at t & t-4
        nd_t = (np.bincount(src, weights=D[t], minlength=SIDE * SIDE) + np.bincount(dst, weights=D[t], minlength=SIDE * SIDE)) / deg
        nd_tm4 = (np.bincount(src, weights=D[t - 4], minlength=SIDE * SIDE) + np.bincount(dst, weights=D[t - 4], minlength=SIDE * SIDE)) / deg
        bf_t = (
            np.bincount(src, weights=B[t].astype(np.float32), minlength=SIDE * SIDE)
            + np.bincount(dst, weights=B[t].astype(np.float32), minlength=SIDE * SIDE)
        ) / deg

        u_hat = dx_all[t] / cl_all[t, :, None]  # [nb, 2]
        dv = vel[t, dst] - vel[t, src]          # [nb, 2]
        v_open = (dv[:, 0] * u_hat[:, 0] + dv[:, 1] * u_hat[:, 1]) / 5.0
        v_shear = np.abs(dv[:, 0] * u_hat[:, 1] - dv[:, 1] * u_hat[:, 0]) / 5.0
        # Exact nematic double-angle (invariant under u_hat -> -u_hat!)
        cos2th = u_hat[:, 0] ** 2 - u_hat[:, 1] ** 2
        sin2th = 2.0 * u_hat[:, 0] * u_hat[:, 1]
        # Exact bond-projected unit deformation u_hat^T A u_hat (invariant under u_hat -> -u_hat!)
        Au = u_hat @ A.T
        uAu = u_hat[:, 0] * Au[:, 0] + u_hat[:, 1] * Au[:, 1]

        t_phys = 0.12 * float(t)
        t_phys_next = 0.12 * float(t + HORIZON)
        phase_now = min(t_phys / max(ramp_time, 1e-4), 1.0)
        phase_next = min(t_phys_next / max(ramp_time, 1e-4), 1.0)
        eps_now = strain_rate * phase_now
        deps_4 = strain_rate * (phase_next - phase_now)
        in_hold = 1.0 if t_phys >= ramp_time else 0.0

        eps_proj_g = (eps_now * uAu) * 10.0
        deps_proj_g = (deps_4 * uAu) * 10.0
        d_rate4_g = (D[t] - D[t - 4]) * 5.0
        d_rate1_g = (D[t] - D[t - 1]) * 10.0
        st_rate4_g = (st_all[t] - st_all[t - 4]) * 5.0
        st_rate1_g = (st_all[t] - st_all[t - 1]) * 10.0
        st_max_g = st_cummax[t] * 5.0

        # Exact first-break step in {0, 1, 2, 3, 4} for active bonds
        b0 = B[t]
        ys_g = np.zeros(len(rest), dtype=np.uint8)
        # Iterate backwards 4->1 so earliest break step wins!
        for k in (4, 3, 2, 1):
            ys_g[B[t + k] & (~b0)] = k

        if sample_train_blocks:
            chosen_idx = rng.choice(len(CAND_BLOCKS), size=6, replace=False)
            blocks = [CAND_BLOCKS[ci] for ci in chosen_idx]
        else:
            blocks = CAND_BLOCKS

        for br, bc in blocks:
            bmap = bmaps[(br, bc)]
            nodes_local = nmaps[(br, bc)]
            npos = P[t, nodes_local] - P[t, nodes_local].mean(0, keepdims=True)
            nx = np.concatenate(
                [
                    npos,                                        # 0:2 (stripped in P1 phys models!)
                    vel[t, nodes_local] / 5.0,                   # 2:4 (rotated by R_g under D4!)
                    nd_t[nodes_local, None],                     # 4
                    ((nd_t - nd_tm4) * 5.0)[nodes_local, None],  # 5
                    node_speed_all[t, nodes_local, None],        # 6
                    bf_t[nodes_local, None],                     # 7
                ],
                axis=-1,
            ).astype(np.float16)

            act = (~B[t, bmap]).astype(np.float32)
            cl = cl_all[t, bmap]
            st = st_all[t, bmap]
            dmg = D[t, bmap]
            L = len(bmap)
            ex = np.stack(
                [
                    act,                                         # 0
                    cl / lr,                                     # 1
                    st * 5.0,                                    # 2
                    dmg,                                         # 3
                    lr / HOR,                                    # 4
                    np.zeros(L, dtype=np.float32),               # 5 (base_logit filled later)
                    d_rate4_g[bmap],                             # 6
                    d_rate1_g[bmap],                             # 7
                    st_rate4_g[bmap],                            # 8
                    st_rate1_g[bmap],                            # 9
                    st_max_g[bmap],                              # 10
                    v_open[bmap],                                # 11
                    v_shear[bmap],                               # 12
                    eps_proj_g[bmap],                            # 13
                    deps_proj_g[bmap],                           # 14
                    np.full(L, phase_now, dtype=np.float32),     # 15
                    cos2th[bmap],                                # 16
                    sin2th[bmap],                                # 17
                    np.full(L, in_hold, dtype=np.float32),       # 18
                    np.full(L, strain_rate * 10.0, dtype=np.float32),  # 19
                ],
                axis=-1,
            ).astype(np.float16)

            bc_loc = b_crit[bmap]
            bs_loc = b_stiff[bmap]
            orc = np.stack([bc_loc * 10.0, (st - bc_loc) * 10.0, bs_loc], axis=-1).astype(np.float16)
            ystep = ys_g[bmap]
            yd = D[t + HORIZON, bmap].astype(np.float16)

            nxs.append(nx); exs.append(ex); orcs.append(orc); ysteps.append(ystep); yds.append(yd)
            metas.append([sid, t, br * 10 + bc])
            if sample_train_blocks:
                m_act = ~B[t, bmap]
                st_fit.append(st[m_act].astype(np.float32))
                y_fit.append((ystep[m_act] > 0).astype(np.float32))

    return (
        np.stack(nxs),
        np.stack(exs),
        np.stack(orcs),
        np.stack(ysteps),
        np.stack(yds),
        np.asarray(metas, dtype=np.int32),
        np.concatenate(st_fit) if st_fit else None,
        np.concatenate(y_fit) if y_fit else None,
    )


def _extract_event_seq(z):
    P = z["positions"].astype(np.float32)  # [65, 1600, 2]
    B = z["broken"]                        # [65, 15130]
    D = z["damage"].astype(np.float32)
    init_cut = z["init_cut"]
    load_mode = int(z["load_mode"])
    strain_rate = float(z["strain_rate"])
    ramp_time = float(z["ramp_time"])
    src, dst, rest, mid_x0 = _G["src"], _G["dst"], _G["rest"], _G["mid_x0"]
    nb = len(rest)

    T = P.shape[0]  # 65 -> 64 transition steps t=1..64
    cl_all = np.linalg.norm(P[:, dst] - P[:, src], axis=-1)
    st_abs = np.abs((cl_all - rest[None, :]) / rest[None, :])

    state_tok = np.zeros((T - 1, 8), dtype=np.float32)
    clock_tok = np.zeros((T - 1, 9), dtype=np.float32)
    raw_nbreak = np.zeros((T - 1,), dtype=np.int32)
    in_hold_arr = np.zeros((T - 1,), dtype=np.uint8)

    lm_oh = np.zeros(4, dtype=np.float32)
    lm_oh[min(max(load_mode, 0), 3)] = 1.0

    for t in range(1, T):
        i = t - 1
        new_mask = B[t] & (~B[t - 1]) & (~init_cut)
        nbreak = int(new_mask.sum())
        raw_nbreak[i] = nbreak
        active = ~B[t]
        ms = float(st_abs[t, active].mean()) if active.any() else 0.0
        if nbreak > 0:
            state_tok[i, 0] = 1.0
            state_tok[i, 1] = 0.0
            b_ids = np.where(new_mask)[0]
            # Centered spatial centroid in [-0.5, +0.5]; presence-masked in loss!
            cx = float(mid_x0[b_ids, 0].mean() / SIDE) - 0.5
            cy = float(mid_x0[b_ids, 1].mean() / SIDE) - 0.5
        else:
            state_tok[i, 0] = 0.0
            state_tok[i, 1] = 1.0
            cx, cy = 0.0, 0.0
        state_tok[i, 2] = math.log1p(nbreak) / 5.0
        state_tok[i, 3] = float(B[t].sum()) / nb
        state_tok[i, 4] = float(D[t].mean()) * 3.0
        state_tok[i, 5] = ms * 10.0
        state_tok[i, 6] = cx
        state_tok[i, 7] = cy

        t_phys = 0.12 * float(t)
        phase = min(t_phys / max(ramp_time, 1e-4), 1.0)
        hold = 1.0 if t_phys >= ramp_time else 0.0
        in_hold_arr[i] = int(hold)
        clock_tok[i, 0] = float(t) / 64.0
        clock_tok[i, 1] = phase
        clock_tok[i, 2] = hold
        clock_tok[i, 3] = max(0.0, (t_phys - ramp_time) / 4.0)
        clock_tok[i, 4] = strain_rate * 10.0
        clock_tok[i, 5:9] = lm_oh

    return state_tok, clock_tok, raw_nbreak, in_hold_arr


def _process_main_scene(path_str: str):
    z = np.load(path_str)
    sid = int(z["scene_id"])
    is_train = sid < TRAIN_END
    split = "train" if is_train else ("val" if sid < VAL_END else "test")
    patch_res = _extract_patches_from_scene(z, EVAL_TIMES, sid=sid, sample_train_blocks=is_train)
    ev_res = _extract_event_seq(z)
    return split, sid, patch_res, ev_res


def _process_paired_scene(args_tuple):
    path_str, pair_idx = args_tuple
    z = np.load(path_str)
    patch_res = _extract_patches_from_scene(z, PAIRED_TIMES, sid=pair_idx, sample_train_blocks=False)
    # Return (pair_idx, nx, ex, orc, ystep, yd, meta)
    return (pair_idx,) + patch_res[:6]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--paired-dir", required=True)
    ap.add_argument("--p0-meta", required=True, help="Reuse exact P0 train-fitted (base_a, base_b) for apples-to-apples parity")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.perf_counter()
    p0m = json.loads(Path(args.p0_meta).read_text(encoding="utf-8"))
    base_a, base_b = float(p0m["base_a"]), float(p0m["base_b"])

    data_dir = Path(args.data_dir)
    files = sorted(data_dir.glob("scene_*.npz"))
    assert len(files) == 1024, f"Expected 1024 scenes, got {len(files)}"
    z0 = np.load(files[0])
    src, dst, rest, x0 = z0["src"], z0["dst"], z0["rest"], z0["x0"]
    ls, ld, lr, center_bond_mask = local_topology()
    d4 = build_d4_tables(ls, ld, lr, center_bond_mask)
    bmaps, nmaps = build_block_maps(src, dst, ls, ld)

    # Zero-lookahead causal proof: corrupt ALL frames tau > t=24 to NaN and assert nx & ex at t=24 are 100% finite & bit-identical!
    _init_worker(src, dst, rest, x0, ls, ld, lr, bmaps, nmaps)
    z_clean = {k: z0[k].copy() for k in z0.files}
    z_corrupt = {k: z0[k].copy() for k in z0.files}
    z_corrupt["positions"][25:] = np.nan
    z_corrupt["damage"] = z_corrupt["damage"].astype(np.float32)
    z_corrupt["damage"][25:] = np.nan
    r_cln = _extract_patches_from_scene(z_clean, (24,), sid=0, sample_train_blocks=False)
    r_cor = _extract_patches_from_scene(z_corrupt, (24,), sid=0, sample_train_blocks=False)
    assert np.isfinite(r_cor[0]).all() and np.isfinite(r_cor[1]).all(), "CAUSAL LEAK: NaN from t>24 leaked into nx/ex!"
    assert np.array_equal(r_cln[0], r_cor[0]) and np.array_equal(r_cln[1], r_cor[1]), "CAUSAL LEAK: t>24 altered nx/ex!"
    print("CAUSAL_ZERO_LOOKAHEAD_PROOF_PASS (t>24 NaN corruption -> bit-exact 0.0 diff on nx & ex)", flush=True)

    buckets = {sp: [[] for _ in range(6)] for sp in ("train", "val", "test")}
    ev_state = np.zeros((1024, 64, 8), dtype=np.float32)
    ev_clock = np.zeros((1024, 64, 9), dtype=np.float32)
    ev_nbreak = np.zeros((1024, 64), dtype=np.int32)
    ev_hold = np.zeros((1024, 64), dtype=np.uint8)

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(src, dst, rest, x0, ls, ld, lr, bmaps, nmaps),
    ) as pool:
        for sp, sid, pres, eres in pool.map(_process_main_scene, [str(f) for f in files]):
            for i in range(6):
                buckets[sp][i].append(pres[i])
            ev_state[sid], ev_clock[sid], ev_nbreak[sid], ev_hold[sid] = eres

        paired_files = sorted(Path(args.paired_dir).glob("pair_*.npz"))
        paired_tasks = [(str(f), idx) for idx, f in enumerate(paired_files)]
        paired_rows = list(pool.map(_process_paired_scene, paired_tasks))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save P1-A Fine Patches
    pack = dict(
        ls=torch.from_numpy(ls),
        ld=torch.from_numpy(ld),
        lr=torch.from_numpy(lr),
        center_bond_mask=torch.from_numpy(center_bond_mask),
        d4=d4,
        base_a=base_a,
        base_b=base_b,
    )
    meta_summary = dict(base_a=round(base_a, 5), base_b=round(base_b, 5), fine_splits={})
    seen_sets = {}
    for sp in ("train", "val", "test"):
        nx = np.concatenate(buckets[sp][0], axis=0)
        ex = np.concatenate(buckets[sp][1], axis=0)
        orc = np.concatenate(buckets[sp][2], axis=0)
        ystep = np.concatenate(buckets[sp][3], axis=0)
        yd = np.concatenate(buckets[sp][4], axis=0)
        meta = np.concatenate(buckets[sp][5], axis=0)
        st_raw = ex[:, :, 2].astype(np.float32) / 5.0
        ex[:, :, 5] = np.clip(base_a * st_raw + base_b, -30.0, 30.0).astype(np.float16)

        assert np.isfinite(nx).all() and np.isfinite(ex).all() and np.isfinite(orc).all()
        seen_sets[sp] = set(int(x) for x in np.unique(meta[:, 0]))
        act_c = (ex[:, :, 0] > 0.5) & center_bond_mask[None, :]
        step_counts = [int((ystep[act_c] == k).sum()) for k in range(5)]
        meta_summary["fine_splits"][sp] = dict(
            patches=int(len(nx)),
            scenes=len(seen_sets[sp]),
            clusters=len({(int(m[0]), int(m[1])) for m in meta}),
            center_active_bonds=int(act_c.sum()),
            center_pos_rate=round(float((ystep[act_c] > 0).mean()), 6),
            center_step_counts=step_counts,
        )
        for k, a in (("nx", nx), ("ex", ex), ("orc", orc), ("ystep", ystep), ("yd", yd), ("meta", meta)):
            pack[f"{sp}_{k}"] = torch.from_numpy(a)

    assert seen_sets["train"].isdisjoint(seen_sets["val"])
    assert seen_sets["train"].isdisjoint(seen_sets["test"])
    assert seen_sets["val"].isdisjoint(seen_sets["test"])

    fine_p = out_dir / "p1_fine_patches.pt"
    torch.save(pack, fine_p)
    meta_summary["fine_file_mb"] = round(fine_p.stat().st_size / (1024 * 1024), 1)

    # 2. Save Paired-Material Counterfactual Patches
    paired_rows.sort(key=lambda r: r[0])
    p_nx = np.concatenate([r[1] for r in paired_rows], axis=0)
    p_ex = np.concatenate([r[2] for r in paired_rows], axis=0)
    p_orc = np.concatenate([r[3] for r in paired_rows], axis=0)
    p_ystep = np.concatenate([r[4] for r in paired_rows], axis=0)
    p_yd = np.concatenate([r[5] for r in paired_rows], axis=0)
    p_meta = np.concatenate([r[6] for r in paired_rows], axis=0)  # [pair_idx 0..63 (even=A, odd=B), t, blk]
    st_raw_p = p_ex[:, :, 2].astype(np.float32) / 5.0
    p_ex[:, :, 5] = np.clip(base_a * st_raw_p + base_b, -30.0, 30.0).astype(np.float16)
    paired_p = out_dir / "p1_paired_mat_patches.pt"
    torch.save(
        dict(
            nx=torch.from_numpy(p_nx),
            ex=torch.from_numpy(p_ex),
            orc=torch.from_numpy(p_orc),
            ystep=torch.from_numpy(p_ystep),
            yd=torch.from_numpy(p_yd),
            meta=torch.from_numpy(p_meta),
            center_bond_mask=torch.from_numpy(center_bond_mask),
        ),
        paired_p,
    )
    meta_summary["paired_file_mb"] = round(paired_p.stat().st_size / (1024 * 1024), 1)
    meta_summary["paired_patches"] = int(len(p_nx))

    # 3. Save P1-B Event Dataset
    ev_p = out_dir / "p1_events.pt"
    torch.save(
        dict(
            state_tok=torch.from_numpy(ev_state),
            clock_tok=torch.from_numpy(ev_clock),
            raw_nbreak=torch.from_numpy(ev_nbreak),
            in_hold=torch.from_numpy(ev_hold),
            train_end=TRAIN_END,
            val_end=VAL_END,
        ),
        ev_p,
    )
    # Event diagnostics (ramp vs hold break rate on test split)
    te_brk = ev_state[VAL_END:, 16:, 0] > 0.5
    te_h = ev_hold[VAL_END:, 16:] > 0
    meta_summary["event_stats"] = dict(
        n_scenes=1024,
        train_scenes=TRAIN_END,
        val_scenes=VAL_END - TRAIN_END,
        test_scenes=1024 - VAL_END,
        test_rollout_break_rate_overall=round(float(te_brk.mean()), 4),
        test_rollout_break_rate_ramp=round(float(te_brk[~te_h].mean()), 4) if (~te_h).any() else None,
        test_rollout_break_rate_hold=round(float(te_brk[te_h].mean()), 4) if te_h.any() else None,
        test_far_bin_break_rate=round(float(te_brk[:, 32:48].mean()), 4),
    )
    meta_summary["wall_s"] = round(time.perf_counter() - t0, 2)
    (out_dir / "p1_datasets_meta.json").write_text(json.dumps(meta_summary, indent=2) + "\n", encoding="utf-8")
    print("P1_DATASETS_DONE:", json.dumps(meta_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
