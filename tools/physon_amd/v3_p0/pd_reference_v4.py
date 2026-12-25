"""Leak-free GPU batched bond-based peridynamics reference (Physon-AMD v0.3 P0).

Fixes the critical material-field leakage found in v0.2 audit:
  - Every scene i uses its OWN independent `np.random.default_rng(int(seeds[i]))` to sample
    per-bond `b_stiff` and `b_crit` (zero cross-batch material-field sharing!).
  - Returns exact per-bond `b_stiff` and `b_crit` so downstream Oracle upper bounds and
    same-geometry / different-material counterfactual panels are directly supported.
  - Supports 4 loading modes (0=uniaxial-X, 1=uniaxial-Y, 2=biaxial-XY, 3=oblique rotated),
    diverse notch positions/lengths/orientations, and per-scene variable `ramp_time`.
"""
import math
import numpy as np
import torch


class Peridynamic2DV4:
    """Batched 40x40 bond-based peridynamics reference with per-scene independent material fields."""

    def __init__(self, side=40, spacing=1.0, horizon=2.6, device="cuda"):
        self.side = side
        self.n = side * side
        self.horizon = horizon
        self.device = torch.device(device)
        grid = (
            torch.stack(
                torch.meshgrid(
                    torch.arange(side, device=self.device),
                    torch.arange(side, device=self.device),
                    indexing="ij",
                ),
                dim=-1,
            )
            .reshape(-1, 2)
            .float()
            * spacing
        )
        self.x0 = grid  # [1600, 2], col0 = row(x), col1 = col(y) matching original pd_reference.py
        src, dst, rest = [], [], []
        for i in range(self.n):
            for j in range(i + 1, self.n):
                d = float((self.x0[j] - self.x0[i]).norm().item())
                if d <= horizon:
                    src.append(i)
                    dst.append(j)
                    rest.append(d)
        self.src = torch.tensor(src, dtype=torch.long, device=self.device)
        self.dst = torch.tensor(dst, dtype=torch.long, device=self.device)
        self.rest = torch.tensor(rest, dtype=torch.float32, device=self.device)
        self.nb = len(self.rest)
        self.xm = 0.5 * (self.x0[self.src, 0] + self.x0[self.dst, 0])
        self.ym = 0.5 * (self.x0[self.src, 1] + self.x0[self.dst, 1])

    def _build_notch_masks(self, notch_xs, notch_ys, notch_lens, notch_angles, load_modes):
        """Line-segment notch masks supporting edge & interior notches at arbitrary orientations."""
        B = len(notch_xs)
        xm = self.xm.cpu().numpy()  # [nb]
        ym = self.ym.cpu().numpy()  # [nb]
        masks = np.zeros((B, self.nb), dtype=bool)
        S = float(self.side)
        for i in range(B):
            lm = int(load_modes[i])
            nx_f = float(notch_xs[i])
            ny_f = float(notch_ys[i])
            nlen = float(notch_lens[i]) * S
            ang = float(notch_angles[i])
            if lm == 0:
                # Edge notch perpendicular to X-tension (left or right edge determined by nx_f sign convention)
                if nx_f >= 0.0:
                    x0, y0 = 0.0, ny_f * S
                    x1, y1 = nlen, ny_f * S + math.tan(ang) * nlen * 0.25
                else:
                    x0, y0 = S - 1.0, ny_f * S
                    x1, y1 = S - 1.0 - nlen, ny_f * S + math.tan(ang) * nlen * 0.25
            elif lm == 1:
                # Edge notch perpendicular to Y-tension (bottom or top edge)
                if ny_f >= 0.0:
                    x0, y0 = nx_f * S, 0.0
                    x1, y1 = nx_f * S + math.tan(ang) * nlen * 0.25, nlen
                else:
                    x0, y0 = nx_f * S, S - 1.0
                    x1, y1 = nx_f * S + math.tan(ang) * nlen * 0.25, S - 1.0 - nlen
            else:
                # Interior or angled slit centered at (nx_f*S, ny_f*S) with length nlen & angle ang
                cx, cy = abs(nx_f) * S, abs(ny_f) * S
                dx = 0.5 * nlen * math.cos(ang)
                dy = 0.5 * nlen * math.sin(ang)
                x0, y0 = cx - dx, cy - dy
                x1, y1 = cx + dx, cy + dy

            vx, vy = x1 - x0, y1 - y0
            v2 = max(vx * vx + vy * vy, 1e-6)
            proj = np.clip(((xm - x0) * vx + (ym - y0) * vy) / v2, 0.0, 1.0)
            px = x0 + proj * vx
            py = y0 + proj * vy
            dist = np.hypot(xm - px, ym - py)
            masks[i] = dist < 0.65
        return torch.tensor(masks, dtype=torch.bool, device=self.device)

    @torch.no_grad()
    def simulate_batch(
        self,
        seeds,
        steps=64,
        substeps=4,
        dt=0.03,
        strain_rates=None,
        load_modes=None,
        load_angles=None,
        ramp_times=None,
        notch_xs=None,
        notch_ys=None,
        notch_lens=None,
        notch_angles=None,
        hetero=0.25,
        stiffness_scales=None,
        crit_scales=None,
        k_base=2.0,
        damping=0.35,
        servo_k=4.0,
    ):
        B = len(seeds)
        if stiffness_scales is None:
            stiffness_scales = np.ones(B, dtype=np.float32)
        if crit_scales is None:
            crit_scales = np.ones(B, dtype=np.float32)
        if strain_rates is None:
            strain_rates = np.full(B, 0.068, dtype=np.float32)
        if load_modes is None:
            load_modes = np.zeros(B, dtype=np.int64)
        if load_angles is None:
            load_angles = np.zeros(B, dtype=np.float32)
        if ramp_times is None:
            ramp_times = np.full(B, 6.0, dtype=np.float32)
        if notch_xs is None:
            notch_xs = np.full(B, 0.30, dtype=np.float32)
        if notch_ys is None:
            notch_ys = np.full(B, 0.50, dtype=np.float32)
        if notch_lens is None:
            notch_lens = np.full(B, 0.28, dtype=np.float32)
        if notch_angles is None:
            notch_angles = np.zeros(B, dtype=np.float32)

        # CRITICAL FIX: Strictly independent RNG per scene i driven by seeds[i]!
        b_stiff_np = np.empty((B, self.nb), dtype=np.float32)
        b_crit_np = np.empty((B, self.nb), dtype=np.float32)
        for i in range(B):
            rng_i = np.random.default_rng(int(seeds[i]))
            b_stiff_np[i] = float(stiffness_scales[i]) * (1.0 + hetero * rng_i.uniform(-1.0, 1.0, self.nb))
            b_crit_np[i] = 0.095 * float(crit_scales[i]) * (1.0 + hetero * rng_i.uniform(-1.0, 1.0, self.nb))

        b_stiff = torch.from_numpy(b_stiff_np).to(self.device)
        b_crit = torch.from_numpy(b_crit_np).to(self.device)
        soft_limit = b_crit * 0.55

        center = self.x0.mean(0)
        x0_c = self.x0 - center  # [N, 2]
        x = x0_c.unsqueeze(0).repeat(B, 1, 1).clone()
        v = torch.zeros_like(x)
        damage = torch.zeros(B, self.nb, device=self.device)
        broken = torch.zeros(B, self.nb, dtype=torch.bool, device=self.device)

        init_cut = self._build_notch_masks(notch_xs, notch_ys, notch_lens, notch_angles, load_modes)
        broken[init_cut] = True
        damage[init_cut] = 1.0

        # Precompute per-scene unit linear deformation matrix A_i so goal(t) = x0_c @ (I + eps_now(t) * A_i)^T
        A_np = np.zeros((B, 2, 2), dtype=np.float32)
        for i in range(B):
            lm = int(load_modes[i])
            if lm == 0:
                A_np[i] = [[1.0, 0.0], [0.0, -0.2]]
            elif lm == 1:
                A_np[i] = [[-0.2, 0.0], [0.0, 1.0]]
            elif lm == 2:
                A_np[i] = [[0.82, 0.0], [0.0, 0.82]]
            else:
                th = float(load_angles[i])
                c, s = math.cos(th), math.sin(th)
                R = np.array([[c, -s], [s, c]], dtype=np.float32)
                D = np.array([[1.0, 0.0], [0.0, -0.2]], dtype=np.float32)
                A_np[i] = R @ D @ R.T
        A_t = torch.from_numpy(A_np).to(self.device)  # [B, 2, 2]
        # Precompute displacement basis delta_goal = x0_c @ A^T -> [B, N, 2]
        delta_goal = torch.einsum("nj,bkj->bnk", x0_c, A_t)

        rates_t = torch.tensor(np.asarray(strain_rates, dtype=np.float32), device=self.device)[:, None, None]
        ramp_t = torch.tensor(np.asarray(ramp_times, dtype=np.float32), device=self.device)[:, None, None].clamp_min(1e-4)
        x0_c_b = x0_c.unsqueeze(0)

        pos_hist = torch.zeros(B, steps + 1, self.n, 2, device=self.device)
        broken_hist = torch.zeros(B, steps + 1, self.nb, dtype=torch.bool, device=self.device)
        damage_hist = torch.zeros(B, steps + 1, self.nb, dtype=torch.float16, device=self.device)

        t = 0.0
        for step in range(steps + 1):
            if step > 0:
                for _ in range(substeps):
                    dx = x[:, self.dst] - x[:, self.src]
                    length = dx.norm(dim=2).clamp_min(1e-6)
                    stretch = (length - self.rest[None, :]) / self.rest[None, :]
                    active = (~broken).float()
                    mag = k_base * b_stiff * stretch * active
                    pair = (mag / length)[:, :, None] * dx
                    f = torch.zeros_like(x)
                    f.index_add_(1, self.src, pair)
                    f.index_add_(1, self.dst, -pair)
                    t += dt
                    phase = torch.clamp(t / ramp_t, max=1.0)
                    eps_now = rates_t * phase
                    goal = x0_c_b + eps_now * delta_goal
                    servo = servo_k * (goal - x) - 0.6 * v
                    v = (v + (f + servo) * dt) * (1.0 - damping * dt)
                    x = x + v * dt
                    inc = (stretch - soft_limit).clamp_min(0.0) * (2.5 * dt)
                    damage = torch.where(broken, damage, torch.clamp(damage + inc, 0.0, 1.0))
                    newly = (~broken) & ((stretch > b_crit) | (damage >= 1.0))
                    broken = broken | newly
                    damage[newly] = 1.0
            pos_hist[:, step] = x
            broken_hist[:, step] = broken
            damage_hist[:, step] = damage.half()

        return {
            "positions": pos_hist.cpu().numpy(),
            "broken": broken_hist.cpu().numpy(),
            "damage": damage_hist.cpu().numpy(),           # FP16
            "b_stiff": b_stiff_np.astype(np.float16),      # FP16 per-bond ground truth!
            "b_crit": b_crit_np.astype(np.float16),        # FP16 per-bond ground truth!
            "src": self.src.cpu().numpy(),
            "dst": self.dst.cpu().numpy(),
            "rest": self.rest.cpu().numpy(),
            "init_cut": init_cut.cpu().numpy(),
            "x0": self.x0.cpu().numpy(),
            "side": self.side,
        }
