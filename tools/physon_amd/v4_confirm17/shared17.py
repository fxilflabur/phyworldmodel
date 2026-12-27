"""Fuse the two training caches. Each target is excited once per load, then forked."""
import torch
from gate32 import W,R,S,digest,read
from twins17 import C,Mesh3,Interior,Rig,DVR,network,parent,images,solid,strict,specimen
from origin17 import timed
from prepare17 import flatten
from fork17 import unique
from trust17 import prefix,rms


def original(device="cuda"):
    lock=parent()
    prior=read(DVR/"records/strategy.json")["prior"]
    return {k:torch.tensor(v,dtype=torch.float32,device=device) for k,v in prior.items()},lock["policy"]


def components(seed):
    m=Mesh3("cuda")
    p,opt=original()
    return dict(m=m,geom=Interior(m),rig=Rig(m),net=solid(seed),prior=p,inverse=network(16,seed,"field")),opt


def feature(model,d,group,offset,opt):
    g,r,base=model["geom"],model["rig"],model["net"]
    frames,shots=images(r,d,group,offset)
    x,policy=unique(model,d["prior"],frames,opt)
    quiet,flex=prefix(g,r,base,d["prior"],policy,shots)
    evidence=torch.cat((quiet,flex))
    labels=torch.arange(len(evidence),device=x.device).ge(len(quiet)).float()
    assert torch.equal(quiet[:,:,:3],flex[:,:,:3])
    assert d["probe_residual"].max()<2e-5 and x[...,3].gt(0).flatten(1).any(1).all()
    return dict(x=x,field=d["field"],gap=d["gap"],signal=evidence,target=labels)


@torch.no_grad()
def create(index):
    assert 0<=index<66 and not (R/"lock.json").exists()
    strict()
    start=C.now()
    group="dev" if index<2 else "fit"
    offset=(index if index<2 else index-2)*32
    seed=101+(index%8)
    model,opt=components(seed)
    def compute():
        return feature(model,specimen(model["m"],group,offset),group,offset,opt)
    # The first full-size warmup is not a stored training case.
    if index==0:
        _,warm=timed(compute,64)
    arrays,perf=timed(compute,64)
    for k,v in arrays.items():
        assert v.isfinite().all(),k
    cpu={k:v.cpu().contiguous() for k,v in arrays.items()}
    f=S/f"work/joint_{index}.pt"
    save=C.now()
    C.store(f,cpu)
    h=digest(f)
    info=dict(enhanced=bool(offset//32%2),gate_inputs=128,assays=192,nominal=96,
              quiet_rms=float(rms(cpu["signal"][:64]).mean()),flex_rms=float(rms(cpu["signal"][64:]).mean()),
              missing=float(cpu["gap"].float().mean()))
    done=C.now()
    print("DATA",index,group,perf,info,flush=True)
    return dict(index=index,source=group,offset=offset,seed=seed,profile=perf,sha=h,name=f.name,info=info,
                bytes=f.stat().st_size,total_s=done-start,write_s=done-save,work_units=64,warm=warm if index==0 else None)


def receipt(j):
    return read(R/("init" if j==0 else "cache")/f"joint_{j}.json")["result"]


def dataset(stage,dev=False):
    keys=("signal","target") if stage==15 else ("x","field","gap")
    files=[]
    for j in (range(2) if dev else range(2,66)):
        rec=receipt(j)
        f=S/"work"/rec["name"]
        assert rec["source"]==("dev" if dev else "fit") and digest(f)==rec["sha"]
        d=C.pack(f)
        files.append({k:d[k] for k in keys})
    return {k:v.cuda() for k,v in flatten(files).items()}
