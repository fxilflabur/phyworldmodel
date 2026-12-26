"""Experiment constants, immutable inputs, bounded output, and timing utilities."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
W = Path(os.environ.get("W", HERE.parent))
S = Path(os.environ.get("S", W / "scratch"))
ROOT = Path(os.environ.get("R", S.parent))
P1 = Path(os.environ.get("P1", HERE.parent / "v3_p1"))
sys.path.insert(0, str(P1 / "src" if (P1 / "src").exists() else P1))
P1_FILE = ROOT / "amd_v03_p1" / "processed" / "p1_fine_patches.pt"
SEEDS = tuple(range(42, 47))
EVAL = tuple(range(6, 49, 6))
H = (1, 4, 8, 16)
CENTER = tuple(r*10+c for r in range(2, 8) for c in range(2, 8))
SPLITS = dict(fit=(0,608), policy=(608,716), dev=(716,793), cal=(793,870), test=(870,1024))
DT = .12
# Characteristic polynomial of the damped 4-substep servo, after eliminating velocity.
SUB = np.array([[1.-.03**2*4*(1-.35*.03),.03*(1-.6*.03)*(1-.35*.03)],
                [-.03*4*(1-.35*.03),(1-.6*.03)*(1-.35*.03)]], dtype=np.float64)
FRAME = np.linalg.matrix_power(SUB, 4)
ALPHA = float(np.linalg.det(FRAME))
BETA = float(FRAME.trace()-1-ALPHA)
RATES = (0., .1, .2, 1/3, .5, .75, 1.)
LABELS = ("0","10","20","33","50","75","100")
POLICIES = ("learned","strain_abs","strain_active","random","oracle","entropy","pointwise")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def pack(file):
    return torch.load(file, mmap=True, map_location="cpu", weights_only=True)


def cpu_state(m):
    return {k: v.detach().cpu().clone() for k,v in m.state_dict().items()}


def setup(seed):
    if "WM04_SLOT" not in os.environ or not os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-"):
        raise RuntimeError("Require project lease and explicit GPU UUID")
    assert torch.cuda.device_count() == 1
    np.random.seed(seed)
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_device(0)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def timings(callback, warm, reps, n):
    for i in range(warm):
        callback(i)
    t = now()
    torch.cuda.reset_peak_memory_stats()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        starts[i].record()
        callback(warm+i)
        ends[i].record()
    sec = now()-t
    ms = [round(a.elapsed_time(b),4) for a,b in zip(starts,ends)]
    return dict(batch=n,warm=warm,reps=reps,examples=n*reps,wall_s=sec,rate=n*reps/sec,
                cuda_ms=ms,median_ms=float(np.median(ms)),peak_MiB=torch.cuda.max_memory_allocated()/2**20)


def k_counts(n,rate):
    indices=np.arange(n+1,dtype=np.float64)
    return np.diff(np.rint(indices*36*rate)).astype(np.int64)
