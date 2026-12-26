"""Model loading is independent of the former (v0.3) model and of test labels."""
from gate32 import W,S,R,read,digest
from inputs4 import source
from physics4 import prepare_mesh,inputs
from features4 import PUBLIC
from transformer4 import FullTransformer,CUTS
import core32 as C
import torch


def data(group,offset=0,n=64):
    assert group in ("cal","dev","fit","release") and n%16==0
    # Reference speed is only used by the scorer. inputs() never exposes it to the model.
    fields=PUBLIC+("v",)
    blocks=[C.load_part(source(group,i),keep=fields) for i in range(offset,offset+n,16)]
    return {k:torch.cat([v[k] for v in blocks]) for k in fields}


def restore(code,seed,phase="screen",device="cuda"):
    assert phase in ("screen","fit","ablate","continuation")
    receipt=read(R/phase/f"train{code}_{seed}.json")["result"]
    f=S/f"models/{phase}_{code}_{seed}.pt"
    assert digest(f)==receipt["weights"]
    model=FullTransformer(receipt["law"])
    model.load_state_dict(C.pack(f),strict=True)
    return model.eval().requires_grad_(False).to(device),CUTS[receipt["access"]],receipt


def timed(fn):
    C.now()
    torch.cuda.reset_peak_memory_stats()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    begin=C.now()
    a.record()
    y=fn()
    b.record()
    elapsed=C.now()-begin
    return y,dict(seconds=elapsed,gpu_ms=a.elapsed_time(b),peak=torch.cuda.max_memory_allocated()/2**20,
                  n=len(y["x"]),steps=len(y["x"][0])-1,residual=y["residual"].tolist(),
                  violations=int(y["violations"].sum()),finite=bool(y["finite"]))


def exact(x,y):
    return all(torch.equal(x[k],y[k]) for k in ("x","v","cum","first"))
