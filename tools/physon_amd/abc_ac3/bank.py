"""Simulation batches shared across seeds. Cache is private and never a controller input."""
from trial import S, now, profile, digest, locked, LINE
import torch
import apparatus as R

N=64
def check(z):
    assert torch.isfinite(torch.cat([v.flatten() for v in z.values()])).all()
    assert (z["cost"][:,:,2]==0).all(), "a probe fractured a bond"
    assert (z["cost"][:,:1]==0).all()
    assert (z["out"][...,2:]>=0).all()


def stats(z):
    check(z)
    n=len(z["geo"]);other=z["out"]
    y=other[:,:,torch.arange(16),torch.arange(16)//4]
    describe=lambda a:torch.quantile(a.flatten(),torch.tensor([0.,.1,.5,.9,1.],device=a.device)).tolist()
    return dict(rate_sensor=describe(z["read"][:,1:,0,3]),work=describe(z["cost"][:,7:,0]),
                wear=describe(z["cost"][:,7:,1]),material=describe(z["param"]),
                failures=describe(other[...,2].sum(-1)),same_action_effect=describe((other[:,7:,:,:,1]-other[:,:1,:,:,1]).abs()),
                by_level=[y[:,:,j::4].mean((0,1,2)).tolist() for j in range(4)],
                late=[describe(y[:,:,j::4,1]) for j in range(4)],count=n)


@torch.no_grad()
def pilot(seed):
    timings=[];dist=[]
    for width in (8,12):
        rig=R.Rig(width)
        for batch in (2,4,8,16):
            def work(i):
                # dev geometry transfer via an independent private stream, no formal sources.
                src=R.specimens(rig,"bench" if width==8 else "widebench",batch*i,batch)
                return R.bank(rig,*src)
            perf=profile(work,batch,batch,1,4)
            z=work(5)
            timings.append(dict(width=width,programs=batch*37*16,**perf))
            print(timings[-1],flush=True)
            if batch==16:dist.append(stats(z))
    return dict(trials=timings,summary=dist,work_units=sum(t["batch"]*6*37*16 for t in timings))


@torch.no_grad()
def larger(seed):
    results=[]
    for width in (8,12):
        rig=R.Rig(width)
        split="bench" if width==8 else "widebench"
        reference={}
        for batch in (16,32,64):
            def f(i):
                return R.bank(rig,*R.specimens(rig,split,256+i*batch,batch))
            timing=profile(f,batch,batch,1,4)
            z=f(0)
            check(z)
            if not reference:reference={k:v[:16].clone() for k,v in z.items()}
            delta=max(float((v[:16]-reference[k]).abs().max()) for k,v in z.items())
            assert delta==0.,delta
            results.append(dict(width=width,programs=batch*37*16,delta=delta,**timing))
            print(results[-1],flush=True)
    return dict(trials=results,work_units=sum(t["batch"]*6*37*16 for t in results))


def path(split,start):
    return S/"cache"/f"{split}_{start:04}.pt"


@torch.no_grad()
def generate(split,idx,batch):
    if split in ("test","both","place","width","low","twins"):locked()
    m=R.Rig(12 if split in ("both","place") else 8)
    here=path(split,idx*N)
    assert not here.exists() and N%batch==0
    t=now();chunks=[]
    for offset in range(0,N,batch):
        chunks.append(R.bank(m,*R.specimens(m,split,idx*N+offset,batch)))
    out={k:torch.cat([chunk[k] for chunk in chunks]) for k in chunks[0]}
    check(out)
    sim=now()-t
    cpu={k:v.cpu() for k,v in out.items()}
    copy=now()-t-sim
    with here.open("xb") as f:torch.save(cpu,f)
    h=digest(here);elapsed=now()-t
    return dict(split=split,index=idx,sha=h,batch=batch,materials=N,programs=N*37*16,simulation_s=sim,
                transfer_s=copy,save_s=elapsed-sim-copy,total_s=elapsed,material_rate=N/elapsed,
                work_units=N*37*16,summary=stats(out) if split in ("fit","dev","policy") else {})


def load(split,n,start=0):
    assert n%N==0 and start%N==0
    chunks=[torch.load(path(split,i),weights_only=True,map_location="cpu") for i in range(start,start+n,N)]
    return {k:torch.cat([chunk[k] for chunk in chunks]).cuda() for k in chunks[0]}
