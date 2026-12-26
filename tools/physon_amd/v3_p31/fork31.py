"""Paired P3 panel. Exact P0 nominal integrator plus a state fork at the end of frame 24.
Source: v3_p0/pd_reference_v4.py, 9c4fa199e7d29336453d9071aaa3b7bfedfd64d2c5ff434830db28e3699adfec.
The GPU topology is copied from the canonical grid. No train/validation trajectory is copied.
"""
import math
import numpy as np
import torch
from pd_reference_v4 import Peridynamic2DV4


class ForkedPD(Peridynamic2DV4):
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
        assert steps==64 and substeps==4 and dt==.03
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
            if step == 24:
                split=(x.clone(),v.clone(),damage.clone(),broken.clone(),t)

        # Counterfactual branch at t=24. Continue for 16 stored frames at a fixed actuator target.
        x,v,damage,broken,t=split
        stopped_phase=torch.clamp(t/ramp_t,max=1.0)
        held=torch.empty((B,17,self.n,2),device=self.device)
        held[:,0]=x
        for step in range(1,17):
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
                phase = stopped_phase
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
            held[:,step]=x
        assert torch.equal(held[:,0],pos_hist[:,24])

        return {
            "hold": held.cpu().numpy(),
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
