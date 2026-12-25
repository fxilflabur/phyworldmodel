import numpy as np
import torch


class Peridynamic2D:
    """Batched bond-based peridynamics reference with pairwise forces and irreversible damage."""

    def __init__(self, side=40, spacing=1.0, horizon=2.6, device="cuda"):
        self.side = side
        self.n = side * side
        self.horizon = horizon
        self.device = torch.device(device)
        grid = torch.stack(torch.meshgrid(torch.arange(side, device=self.device), torch.arange(side, device=self.device), indexing="ij"), dim=-1).reshape(-1, 2).float() * spacing
        self.x0 = grid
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
        gx = self.x0[:, 0]
        self.left = torch.where(gx < spacing * 1.5)[0]
        self.right = torch.where(gx > (side - 1.5) * spacing)[0]
        xm = 0.5 * (self.x0[self.src, 0] + self.x0[self.dst, 0])
        ym = 0.5 * (self.x0[self.src, 1] + self.x0[self.dst, 1])
        self.xm, self.ym = xm, ym

    def simulate_batch(self, seeds, steps=64, substeps=4, dt=0.03, strain_rates=None, notch_xs=None, notch_ys=None, hetero=0.25, stiffness_scales=None, crit_scales=None, k_base=2.0, damping=0.35, ramp_time=6.0, servo_k=4.0):
        B = len(seeds)
        rng = np.random.default_rng(12345)
        center = self.x0.mean(0)
        x = (self.x0 - center).unsqueeze(0).repeat(B, 1, 1).clone()
        v = torch.zeros_like(x)
        if stiffness_scales is None:
            stiffness_scales = np.ones(B)
        if crit_scales is None:
            crit_scales = np.ones(B)
        b_stiff = torch.tensor(np.array([stiffness_scales[i] * (1.0 + hetero * rng.uniform(-1, 1, self.nb)) for i in range(B)], dtype=np.float32), device=self.device)
        b_crit = torch.tensor(np.array([0.095 * crit_scales[i] * (1.0 + hetero * rng.uniform(-1, 1, self.nb)) for i in range(B)], dtype=np.float32), device=self.device)
        damage = torch.zeros(B, self.nb, device=self.device)
        broken = torch.zeros(B, self.nb, dtype=torch.bool, device=self.device)
        strain_rates = np.asarray(strain_rates if strain_rates is not None else np.full(B, 0.25), dtype=np.float32)
        notch_xs = np.asarray(notch_xs if notch_xs is not None else np.full(B, 0.3), dtype=np.float32)
        notch_ys = np.asarray(notch_ys if notch_ys is not None else np.full(B, 0.5), dtype=np.float32)

        cut_x = torch.tensor(notch_xs * self.side, dtype=torch.float32, device=self.device)[:, None]
        cut_y = torch.tensor(notch_ys * self.side, dtype=torch.float32, device=self.device)[:, None]
        init_cut = (torch.abs(self.ym[None, :] - cut_y) < 0.62) & (self.xm[None, :] < cut_x)
        broken[init_cut] = True
        damage[init_cut] = 1.0

        rates_t = torch.tensor(strain_rates, device=self.device)[:, None]
        pos_hist = torch.zeros(B, steps + 1, self.n, 2, device=self.device)
        broken_hist = torch.zeros(B, steps + 1, self.nb, dtype=torch.bool, device=self.device)
        damage_hist = torch.zeros(B, steps + 1, self.nb, dtype=torch.float16, device=self.device)

        t = 0.0
        x0_centered_x = (self.x0[:, 0] - center[0]).unsqueeze(0).repeat(B, 1)
        left0 = self.x0[self.left, 0] - center[0]
        right0 = self.x0[self.right, 0] - center[0]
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
                    eps_now = rates_t * min(1.0, t / max(ramp_time, 1e-6))
                    goal = torch.zeros_like(x)
                    goal[:, :, 0] = x0_centered_x * (1.0 + eps_now)
                    goal[:, :, 1] = (self.x0[:, 1] - center[1]).unsqueeze(0) * (1.0 - 0.2 * eps_now)
                    servo = servo_k * (goal - x) - 0.6 * v
                    f_all = f + servo
                    v = (v + f_all * dt) * (1.0 - damping * dt)
                    x = x + v * dt
                    soft_limit = b_crit * 0.55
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
            "damage": damage_hist.cpu().numpy().astype(np.float32),
            "src": self.src.cpu().numpy(),
            "dst": self.dst.cpu().numpy(),
            "rest": self.rest.cpu().numpy(),
            "init_cut": init_cut.cpu().numpy(),
            "x0": self.x0.cpu().numpy(),
            "side": self.side,
        }

    def simulate(self, seed=0, **kwargs):
        out = self.simulate_batch([seed], **kwargs)
        return {k: (v[0] if k not in ("src", "dst", "rest", "x0", "side") else v) for k, v in out.items()}


if __name__ == "__main__":
    import time
    t0 = time.time()
    sim = Peridynamic2D()
    out = sim.simulate_batch(list(range(16)))
    active_new = out["broken"] & ~out["init_cut"][:, None, :]
    counts = active_new[-1].sum(1)
    print("batch16_seconds", round(time.time() - t0, 2), "new_breaks_mean", float(counts.mean()), "min_max", int(counts.min()), int(counts.max()))
