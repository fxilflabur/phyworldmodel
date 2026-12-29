"""Private parent package, reproducible experiment bookkeeping and shared runtime."""
import os, sys, json, hashlib, time, contextlib
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("FT_ROOT", ".")).resolve()
PARENT = Path(os.environ.get("FT_PARENT", ROOT / "physon-followup")).resolve()
RECEIPT = Path(os.environ.get("FT_RECEIPT", ROOT))
SEEDS = tuple(range(101,109))
SHAPES = ((6,5,5),(5,5,5),(7,5,5),(6,6,5),(8,5,5),(6,5,6),(8,6,5))
LOG = []
if not __debug__:
    raise RuntimeError("Keep assertions enabled")


def sha(path):
    h = hashlib.sha256()
    with open(path,"rb") as f:
        for data in iter(lambda:f.read(1024*1024),b""):
            h.update(data)
    return h.hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf8") as f:
        json.dump(obj,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
        f.write("\n")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def sync():
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()


@contextlib.contextmanager
def timed(name,n=0,**info):
    sync()
    t=time.monotonic()
    if torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats()
    yield
    sync()
    secs=time.monotonic()-t
    row=dict(name=name,seconds=secs,n=n,rate=n/secs,**info)
    if torch.cuda.is_initialized():
        row.update(peak_mib=torch.cuda.max_memory_allocated()/1048576,
                   reserved_mib=torch.cuda.max_memory_reserved()/1048576)
    LOG.append(row)
    print("COST",json.dumps(row),flush=True)
    with (RECEIPT/"timing.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(row)+"\n")


def runtime(seed=101,device="cuda"):
    if seed not in SEEDS:
        raise ValueError(seed)
    if device=="cuda" and (not os.environ.get("FT_RECEIPT") or torch.cuda.device_count()!=1):
        raise RuntimeError("Acquire a single GPU lease first")
    if str(PARENT) not in sys.path:
        sys.path.insert(0,str(PARENT))
    from revision20 import FollowUp
    import revision20
    assert Path(revision20.__file__).resolve().parent==PARENT
    torch.manual_seed(seed)
    app=FollowUp(seed,device)
    assert torch.are_deterministic_algorithms_enabled()
    return app


def tensorcopy(z):
    return {k:v.clone() for k,v in z.items()}


def cat(rows):
    return {k:torch.cat([r[k] for r in rows]) for k in rows[0]}


def split(y,lo,hi):
    return {k:v[lo:hi] for k,v in y.items()}


def numpy(z):
    return z.detach().cpu().numpy().copy()


def save(path,arrays):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f:
        np.savez_compressed(f,**{k:(numpy(v) if torch.is_tensor(v) else v) for k,v in arrays.items()})


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def read_device(path,device):
    return {k:torch.as_tensor(v,device=device) for k,v in load(path).items()}


def solid(app):
    return app.primary.parent.parent.network(10)


@torch.no_grad()
def estimate(app,m,rig,p,packets,matched=True):
    """Exact FT19 and FT19R inference on public fields and registered camera images."""
    u=app.primary
    base=solid(app)
    x=u.mgmt.observe(m,rig,p,base,packets,matched)
    old=u.reader.estimate(m,u.model("B"),x,p,app.policy["prior"],app.policy["decode"])
    old["uncertain"]=u.aux.supplemental(m,p,base,x,old,u.model("E"))
    new=app.material.correct(m,p,base,x,old,app.model("B"),app.policy["field"])
    return old,{k:new[k] for k in old}
