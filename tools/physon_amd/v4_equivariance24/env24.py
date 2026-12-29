"""Pinned parent runtime and local resource accounting."""
from pathlib import Path
import os,sys,json,time,hashlib
import numpy as np
import torch

SRC=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("RUN24",SRC))
PARENT=Path(os.environ.get("FT_ROOT",ROOT/"physon-continuity"))
SEEDS=tuple(range(101,109))
HELD={}
if not __debug__:
    raise RuntimeError("Assertions must be enabled")


def sha(f):
    a=hashlib.sha256()
    with Path(f).open("rb") as inp:
        for part in iter(lambda:inp.read(1048576),b""):
            a.update(part)
    return a.hexdigest()


def read(f):
    return json.loads(Path(f).read_text(encoding="utf8"))


def write(f,values):
    f=Path(f)
    f.parent.mkdir(parents=True,exist_ok=True)
    with f.open("x",encoding="utf8") as fp:
        json.dump(values,fp,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)
        fp.write("\n")


def numpy(x):
    return x.detach().cpu().numpy().copy()


def save(f,**d):
    Path(f).parent.mkdir(parents=True,exist_ok=True)
    with Path(f).open("xb") as fp:
        np.savez_compressed(fp,**{k:numpy(v) if torch.is_tensor(v) else v for k,v in d.items()})


def clock():
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    return time.monotonic()


def runtime(seed=101,device="cuda"):
    if (seed,device) not in HELD:
        sys.path.insert(0,str(PARENT))
        from portable23 import Session
        a=Session(seed,device)
        from materials_c import network
        a.physics=network(a.app,"broad",a.locks["coverage"]["weights"])
        a.seed=seed
        a.device=torch.device(device)
        assert torch.are_deterministic_algorithms_enabled()
        HELD[(seed,device)]=a
    return HELD[seed,device]
