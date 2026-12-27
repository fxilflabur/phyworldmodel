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



def check_path(m,pr,geo,z):
    n=len(geo)
    idx=torch.arange(n,device=m.device)
    ix=idx%30+7
    first,second=m.paths[ix].T
    s,h=R.measure(m,pr,R.initial(pr),first,0)
    s,g=R.measure(m,pr,s,second,1)
    action=(idx*7+1)%32
    y,f=R.execute(m,pr,s,action,audit=True)
    assert torch.equal(h,z["read"][idx,ix,0]) and torch.equal(g,z["read"][idx,ix,1])
    delta=float((y-z["out"][idx,ix,action]).abs().max())
    assert delta<1.e-5,delta
    return dict(delta=delta,flags=f.tolist())


@torch.no_grad()
def trial(seed):
    result=[];audit=[]
    for width in (8,12):
        m=R.Rig(width)
        for batch in (8,16,32):
            def one(i):
                return R.bank(m,*R.specimens(m,"bench" if width==8 else "widebench",32*i,batch))
            timing=profile(one,batch,batch,1,4)
            print(width,timing,flush=True)
            result.append(dict(width=width,**timing))
        pr,geo=R.specimens(m,"bench" if width==8 else "widebench",32*5,32)
        z=R.bank(m,pr,geo)
        check(z);audit.append(check_path(m,pr,geo,z))
    return dict(trials=result,audit=audit,verified=True,work_units=sum(t["valid_cases"] for t in result)*37*32,
                batch={str(w):max((v for v in result if v["width"]==w),key=lambda q:q["rate"])["batch"] for w in (8,12)})


def path(split,start):
    return S/"cache"/f"{split}_{start:04}.pt"


@torch.no_grad()
def generate(split,idx,batch):
    if split in ("test","both","place","width","noise","twins","notch","novel"):locked()
    m=R.Rig(12 if R.wide(split) else 8)
    count=16 if LINE=="c" and split in ("fit","dev","cal") else 32
    batch=int(batch[str(m.width)])
    here=path(split,idx*N)
    assert not here.exists() and N%batch==0
    t=now();chunks=[]
    for offset in range(0,N,batch):
        chunks.append(R.bank(m,*R.specimens(m,split,idx*N+offset,batch),n_actions=count))
    out={k:torch.cat([chunk[k] for chunk in chunks]) for k in chunks[0]}
    check(out)
    sim=now()-t
    cpu={k:v.cpu() for k,v in out.items()}
    copy=now()-t-sim
    with here.open("xb") as f:torch.save(cpu,f)
    h=digest(here);elapsed=now()-t
    return dict(split=split,index=idx,sha=h,batch=batch,materials=N,programs=N*37*count,simulation_s=sim,
                transfer_s=copy,save_s=elapsed-sim-copy,total_s=elapsed,material_rate=N/elapsed,
                work_units=N*37*count,actions=count)


def load(split,n,start=0):
    assert n%N==0 and start%N==0
    chunks=[torch.load(path(split,i),weights_only=True,map_location="cpu") for i in range(start,start+n,N)]
    return {k:torch.cat([chunk[k] for chunk in chunks]).cuda() for k in chunks[0]}
