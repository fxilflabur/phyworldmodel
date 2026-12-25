import math
from dataclasses import dataclass

import numpy as np


MODES = ("free", "spring", "rigid")


@dataclass
class PhysicsParams:
    link_mode: str
    stiffness: float
    damping_ratio: float
    rest_gap: float
    gap_offset: float
    relative_velocity: float
    mass_ratio: float
    restitution: float


class ProvisionalAnalyticBackend:
    name = "provisional_analytic"

    def simulate(self, params, seed, duration=1.6, frame_count=8):
        rng = np.random.default_rng(seed)
        pa = 1.0
        pb = pa * params.mass_ratio
        mode = params.link_mode
        k = params.stiffness
        if mode == "free":
            k = 0.0
        elif mode == "rigid":
            k = 900.0
        zeta = max(params.damping_ratio, 0.0) if mode == "spring" else 0.65 if mode == "rigid" else 0.0
        m_eff = pa * pb / (pa + pb)
        c = 2.0 * zeta * math.sqrt(max(k, 1.0) * m_eff) if mode != "free" else 0.0
        rest = params.rest_gap
        x = np.array([-params.gap_offset * 0.5, params.gap_offset * 0.5], dtype=float)
        x[1] += rest
        v = np.array([-params.relative_velocity * pb / (pa + pb), params.relative_velocity * pa / (pa + pb)], dtype=float)
        e = float(np.clip(params.restitution, 0.5, 1.0))
        dt = 0.0025
        total_steps = int(round(duration / dt))
        sample_steps = [int(round(i * duration / (frame_count - 1) / dt)) for i in range(frame_count)]
        records = []
        events = []

        def force(x0, v0, x1, v1):
            gap = x1 - x0
            rel_v = v1 - v0
            return k * (gap - rest) + c * rel_v

        for step in range(total_steps + 1):
            t = step * dt
            if step in sample_steps:
                gap = float(x[1] - x[0])
                records.append({
                    "time_s": round(t, 6),
                    "x_a_m": round(float(x[0]), 6),
                    "x_b_m": round(float(x[1]), 6),
                    "v_a_m_s": round(float(v[0]), 6),
                    "v_b_m_s": round(float(v[1]), 6),
                    "gap_m": round(abs(gap), 6),
                    "signed_gap_m": round(gap, 6),
                })
            if step == total_steps:
                break
            f = force(x[0], v[0], x[1], v[1])
            v[0] += dt * f / pa
            v[1] -= dt * f / pb
            x += dt * v
            min_sep = 0.65
            if x[1] - x[0] < min_sep and v[1] < v[0]:
                mid = 0.5 * (x[0] + x[1])
                x[0] = mid - min_sep * 0.5
                x[1] = mid + min_sep * 0.5
                va, vb = float(v[0]), float(v[1])
                total_m = pa + pb
                v[0] = (pa * va + pb * vb - pb * e * (va - vb)) / total_m
                v[1] = (pa * va + pb * vb + pa * e * (va - vb)) / total_m
                events.append({"type": "contact", "time_s": round(t + dt, 6), "restitution": e})
        if not np.isfinite([r["x_a_m"] for r in records]).all():
            raise FloatingPointError(f"non-finite simulation seed={seed}")
        return {
            "backend": self.name,
            "simulator_version": "1.0-analytic-coupled-2mass",
            "seed": seed,
            "internal_dt_s": dt,
            "duration_s": duration,
            "effective_parameters": {
                "link_mode": mode,
                "stiffness": float(k),
                "damping": float(c),
                "damping_ratio": float(zeta),
                "rest_gap_m": rest,
                "mass_a_kg": pa,
                "mass_b_kg": pb,
            },
            "link_truth": {
                "link_type": mode,
                "stiffness_n_m": float(k),
                "stiffness_source": "simulator_truth",
            },
            "events": events,
            "frames": records,
        }
