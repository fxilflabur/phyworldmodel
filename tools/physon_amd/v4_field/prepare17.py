"""Extract supervised records strictly from fit/development partitions."""
import torch
from gate32 import R,W,S,digest,read
from origin17 import C,strict,solid,motion,pictures,timed
from families import make15,make16
from matter16 import Interior,specimen,frame_basis
from volume13 import Mesh3,DATES
from rig13 import Rig
from probe16 import pictures16,observe16
from local15 import run15,zero_center

BLOCKS={15:24,16:64,17:8}
DEV={15:2,16:2,17:1}


def flatten(samples):
    return {k:torch.cat([x[k] for x in samples]) for k in samples[0]}


def local(j,g,seed):
    m=Mesh3("cuda")
    rig=Rig(m)
    d=make15(m,g,j*64,64)
    views=pictures(rig,d["truth"],15,g,j*64)
    axes=frame_basis(m,d["prior"]["x"])
    base=solid(seed)
    obs=motion(seed)
    records=[]
    for mode,gains in (("rigid",(.82,.54)),("smooth",(.9,.65)),("smooth",(.55,.27))):
        out=run15(rig,base,obs,None,d["prior"],views,mode,gains,True)
        assert not out["violations"].any()
        cache=out["training"]
        x=torch.stack([a["x"] for a in cache],1)
        v=torch.stack([a["v"] for a in cache],1)
        labels=[]
        for i,s in enumerate(DATES):
            dx=zero_center(m,d["truth"]["x"][:,s//4]-x[:,i])
            dv=zero_center(m,d["truth"]["v"][:,s//4]-v[:,i])
            labels.append(torch.cat((specimen(dx,axes),specimen(dv,axes)),2))
        z={k:torch.stack([a[k] for a in cache],1) for k in ("node","camera","live")}
        z.update(target=torch.stack(labels,1))
        records.append(z)
        del out,cache
    return flatten(records),dict(inputs=64,records=192,arrivals=len(DATES),fitting_dates=5,shape="nodes")


def inverse(j,g,seed):
    m=Mesh3("cuda")
    geom=Interior(m)
    rig=Rig(m)
    d=make16(m,g,j*32,32,False)
    frames,r=pictures16(geom,rig,d,g,j*32)
    x=observe16(geom,rig,d["prior"],solid(seed),frames)
    diff=(x[::2,...,:3]-x[1::2,...,:3]).abs().mean()
    assert diff>0 and r.max()<=2.e-5
    return dict(x=x,field=d["material"],gap=d["gap"]),dict(inputs=64,records=64,assays=192,
        family_count=32,max_residual=float(r.max()),fractures=0,pressure=float(d["gap"].float().mean()),
        contrast=float(diff),coverage=float(x[...,3].gt(0).float().mean()),shape="sensor")


@torch.no_grad()
def create(stage,index):
    assert 0<=index<BLOCKS[stage]+DEV[stage] and not (R/"lock.json").exists()
    strict()
    g="dev" if index<DEV[stage] else "fit"
    j=index if g=="dev" else index-DEV[stage]
    seed=101+(j%8)
    if stage==17:
        from support17 import prepare
        generator=prepare
    else:
        generator=local if stage==15 else inverse
    start=C.now()
    (arrays,info),perf=timed(lambda:generator(j,g,seed),64)
    for k,v in arrays.items():
        assert v.isfinite().all(),k
    cpu={k:v.cpu().contiguous() for k,v in arrays.items()}
    f=S/f"work/learn{stage}_{index}.pt"
    save=C.now()
    C.store(f,cpu)
    h=digest(f)
    done=C.now()
    print("CACHE",stage,index,g,f.stat().st_size,info,flush=True)
    return dict(stage=stage,index=index,source=g,offset=j,seed=seed,info=info,profile=perf,sha=h,name=f.name,
                bytes=f.stat().st_size,total_s=done-start,write_s=done-save,work_units=64)


def receipt(stage,index):
    phase="init" if index==0 else "cache"
    return read(R/phase/f"cache{stage}_{index}.json")["result"]


def dataset(stage,dev=False):
    files=[]
    for j in (range(DEV[stage]) if dev else range(DEV[stage],BLOCKS[stage]+DEV[stage])):
        rec=receipt(stage,j)
        f=S/"work"/rec["name"]
        assert rec["source"]==("dev" if dev else "fit") and digest(f)==rec["sha"]
        files.append(C.pack(f))
    return {k:v.cuda() for k,v in flatten(files).items()}
