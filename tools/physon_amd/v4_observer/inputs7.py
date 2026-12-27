"""FT7 provenance, non-test observation tapes and score-only material targets."""
from pathlib import Path
import json
import os
import numpy as np
import torch
import core32 as C
from gate32 import W,S,R,digest,read,persist
from inputs4 import pins,S32,source
from teacher32 import schedule as original
from controls4 import FW,WS

F6,K6,FA,FM=[Path(os.environ[k]) for k in ("F6","K6","FA","FM")]
LOCK2="a471e573786758f9f1499c539a4d43293acb9c7c2ff24297b3ed059c1b3b4ed8"
LOCK6="bbd0fab33054c1b74761f65f7324c6cbd799d3843bff13712030e7efd90755e7"
FAST="7ed5e58f272eb4c8e733c66d3b7c5048ec249117d5143718aac53dcf7752af6e"
MEM="f00cd568c342e6f1e9e3b06fa791fd983c1e68df0d3e05b5cc6ecfc292419543"
ROOTS={"FT2":(FW,WS,"frozen.json",LOCK2),"FT6":(F6,K6,"lock.json",LOCK6)}
SEEDS=tuple(range(101,109))
PRIORS=("FT2","FT6")
FRAMES=(36,40,44,48)
SENSOR={"fit":2026127111,"dev":2026127112,"cal":2026127113,
        "main":2026127121,"low":2026127122,"stress":2026127123}
SIZES={"fit":512,"dev":64,"cal":64,"main":256,"low":64,"stress":128}


def weight(prior,seed):
    assert seed in SEEDS
    work,store,file,key=ROOTS[prior]
    path=work/"records"/file
    assert digest(path)==key
    f=store/"models"/(("refit_STE_" if prior=="FT2" else "all_ste_")+str(seed)+".pt")
    assert digest(f)==read(path)["weights"][f.name]
    return f


def check_priors():
    pins()
    assert digest(R/"sources.json")=="7344a7db82f1ca6f3d94d2fcfb3d5d620d679db4935f986096394e7671b31a17"
    ft=Path(os.environ["FT"])
    for stage,name,ref in [(FA,"fast.json",FAST),(FM,"lock.json",MEM),
            (ft,"frozen.json","7f2049f52de49b7aa8184ca3dd5e638fac78e3fd1d004f6f468b978ab9cb9254")]:
        f=stage/"records"/name
        assert digest(f)==ref
        z=read(f)
        for k,h in z.get("scripts",z.get("programs")).items():
            assert digest(stage/k)==h,k
    assert read(FM/"records/tables/summary.json")["cost64"]
    return {p:{str(i):digest(weight(p,i)) for i in SEEDS} for p in PRIORS}


def load_core(prior,seed,fast=False):
    from transformer4 import FullTransformer
    net=FullTransformer("C")
    net.load_state_dict(C.pack(weight(prior,seed)),strict=True)
    net=net.requires_grad_(False).eval().cuda()
    if not fast:
        return net
    from chunked import chunked
    assert digest(FM/"records/lock.json")==MEM and digest(FA/"records/fast.json")==FAST
    z=read(FM/"records/lock.json")
    return chunked(net,z["config"],z["option"])


def materials(ids,params,sigma=.25):
    """Solver-side generation only. Never expose these values to the predictor."""
    a=np.empty((len(ids),C.E,2),np.float32)
    for i,j in enumerate(ids):
        rng=np.random.default_rng(int(j))
        a[i,:,0]=float(params["stiffness_scales"][i])*(1.+sigma*rng.uniform(-1.,1.,C.E))
        a[i,:,1]=.095*float(params["crit_scales"][i])*(1.+sigma*rng.uniform(-1.,1.,C.E))
    a[:,:,0]*=2.
    return torch.from_numpy(a)


def compress(d,mat,mode,group,start):
    # Frame subsampling in the storage layer is separate from packet delivery.
    n=len(mode)
    sig,vis=(.0016,.40) if group=="stress" else (.0008,.60)
    x=d["x"][:,::4].contiguous().cpu()
    v=d["v"][:,::4].contiguous().cpu()
    first=d["first"].cpu().clone()
    assert x.shape==(n,65,C.N,2) and x.isfinite().all() and v.isfinite().all()
    noise=np.empty((n,4,C.N,2),np.float32)
    seen=np.empty((n,4,C.N),bool)
    probe=np.empty((n,4,C.E),bool)
    for i in range(n):
        rng=np.random.default_rng([SENSOR[group],start+i])
        seen[i]=rng.random((4,C.N))<vis
        noise[i]=rng.normal(0,sig,(4,C.N,2))
        probe[i]=rng.random((4,C.E))<.5
    return dict(x=x,v=v,first=first,target=mat,mode=torch.as_tensor(mode).long(),noise=torch.from_numpy(noise),
                seen=torch.from_numpy(seen),probe=torch.from_numpy(probe),
                **{k:d[k].cpu().clone() for k in ("axis","rate","ramp","A")})


def store(group,start,payload):
    target=S/("work" if group in ("fit","dev","cal") else "data")/f"{group}_{start:04d}.pt"
    C.store(target,payload)
    return dict(name=target.name,sha=digest(target),size=target.stat().st_size)


def prepare():
    import time
    torch.set_num_threads(3)
    rec=check_priors()
    files={}
    for split in ("dev","cal","fit"):
        t=time.monotonic()
        args=original(split)
        for i in range(0,SIZES[split],16):
            f=source(split,i)
            assert digest(f)==read(R/"sources.json")["raw"][f.name]
            d=C.pack(f)
            expect=np.arange(i,i+16)+C.STARTS[C.GROUPS.index(split)]
            assert np.array_equal(d["material_id"].numpy(),expect)
            params={k:v[i:i+16] for k,v in args.items()}
            assert np.array_equal(params["load_modes"],d["mode"].numpy())
            mat=materials(expect,params)
            reduced=compress(d,mat,params["load_modes"],split,i)
            saved=store(split,i,reduced)
            files[saved["name"]]=saved
            del d,reduced
        print("PREPARED",split,SIZES[split],time.monotonic()-t,flush=True)
    persist("prepared",dict(inputs=digest(R/"sources.json"),weights=rec,cores=[LOCK2,LOCK6],fast=[FAST,MEM],
                            sensor=SENSOR,files=files,script=digest(Path(__file__)),frame=FRAMES))


def data(group,start=0,n=64):
    assert group in SIZES and min(start,n)>=0 and n>0 and start+n<=SIZES[group] and not start%16 and not n%16
    train=group in ("fit","dev","cal")
    meta=read(R/("prepared.json" if train else "panel.json"))
    if not train:
        assert meta["lock"]==digest(R/"lock.json")
    chunks=[]
    for i in range(start,start+n,16):
        f=S/("work" if train else "data")/f"{group}_{i:04d}.pt"
        assert digest(f)==meta["files"][f.name]["sha"]
        chunks.append(C.pack(f))
    return {k:torch.cat([p[k] for p in chunks]).cuda() for k in chunks[0]}


if __name__=="__main__":
    prepare()
