import argparse
import json
import time
from pathlib import Path

import numpy as np

from pd_reference import Peridynamic2D


def generate(out_dir, count=96, side=40, batch_size=16):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sim = Peridynamic2D(side=side, device="cuda")
    rng = np.random.default_rng(20261225)
    t0 = time.time()
    done = 0
    for start in range(0, count, batch_size):
        bs = min(batch_size, count - start)
        seeds = [1000 + start + i for i in range(bs)]
        rates = rng.uniform(0.05, 0.075, size=bs)
        nx = rng.uniform(0.22, 0.40, size=bs)
        ny = rng.uniform(0.36, 0.64, size=bs)
        ss = rng.uniform(0.90, 1.10, size=bs)
        cs = rng.uniform(0.68, 0.88, size=bs)
        out = sim.simulate_batch(seeds, strain_rates=rates, notch_xs=nx, notch_ys=ny, stiffness_scales=ss, crit_scales=cs)
        for i in range(bs):
            idx = start + i
            np.savez_compressed(
                out_dir / f"scene_{idx:03d}.npz",
                positions=out["positions"][i], broken=out["broken"][i], damage=out["damage"][i],
                src=out["src"], dst=out["dst"], rest=out["rest"], init_cut=out["init_cut"][i], x0=out["x0"],
                strain_rate=np.float32(rates[i]), notch_x=np.float32(nx[i]), notch_y=np.float32(ny[i]),
                stiffness_scale=np.float32(ss[i]), crit_scale=np.float32(cs[i]), scene_id=np.int64(idx),
            )
            done += 1
        print(f"PD_PROGRESS {done}/{count} elapsed={time.time() - t0:.1f}s", flush=True)
    (out_dir / "generation_info.json").write_text(json.dumps({"count": count, "side": side, "wall_seconds": round(time.time() - t0, 2), "seed": 20261225}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--count", type=int, default=96)
    p.add_argument("--side", type=int, default=40)
    a = p.parse_args()
    generate(a.out, a.count, a.side)
