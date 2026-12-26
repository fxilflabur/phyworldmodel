"""One-time GPU packing of true prefixes for supervised training only."""
from pathlib import Path
import time
import numpy as np
import torch

from core32 import W,S,E,N,B,EARLY,LATE,Mesh,group_for,shards,pack,store,digest,load_part,now,read_json
from regions32 import Components,History,program,observed,pooled
from heads32 import observe,init_static,dynamic,local_support,hazard_input

FRAMES=(20,24,28,32,36,40,45,52)
GRAPH_FIELDS=("region","roots","fr","to","weight","slot")
COLUMNS=("base","dyn","extra","unit","s","peak","alive","damage_inc","new","force","mag")


def cache_name(f):
    return S/"work"/("cache_"+f.name)


def batch_info(m,d,frame,offset,base,peak,controls):
    # One transition per full-graph snapshot, across all phases of a frame.
    k=frame*4+offset
    x=d["x"][:,k]
    v=(x-d["x"][:,k-1])/.03
    s,u=m.geometry(x)
    mask=d["first"]>k
    next_event=d["first"]==k+1
    assert not (next_event&~mask).any()
    dd=(d["damage"][:,k+1].float()-d["damage"][:,k].float()).clamp(0,.01)
    dyn=dynamic(m,controls,x,v,k,s,u,local_support(m,mask))
    return dict(base=base.half(),dyn=dyn.half(),extra=hazard_input(dyn,s,peak).half(),unit=u.half(),
                s=s,peak=peak,alive=mask,damage_inc=dd.half(),new=next_event,
                force=d["internal"][:,k],mag=d["mag"][:,k])


def prior_peaks(mesh,d,steps):
    # True monotone excursions up to (excluding) k. No access to k+1.
    x=d["x"]
    high=x.new_zeros(len(x),E)
    seen=0
    for k in steps:
        while seen<k:
            end=min(seen+16,k)
            xx=x[:,seen:end].reshape(-1,N,2)
            current=mesh.geometry(xx)[0].view(len(x),end-seen,E)
            high=torch.maximum(high,current.amax(1))
            seen=end
        yield high


def encode_cache(mesh,d,offset):
    controls=program(mesh,d)
    snapshots=[]
    comps=[]
    base1=init_static(mesh,controls,observe(d,EARLY),EARLY)[0]
    base2=init_static(mesh,controls,observe(d,LATE),LATE)[0]
    for f in range(4,max(FRAMES)+1):
        obs=observed(mesh,controls,d,f)
        group=Components(mesh,obs["alive"])
        x=pooled(obs,group)
        entry={name:getattr(group,name) for name in GRAPH_FIELDS}
        entry["input"]=x
        comps.append(entry)
    steps=[4*f+(offset+j)%4 for j,f in enumerate(FRAMES)]
    for idx,(f,peak) in enumerate(zip(FRAMES,prior_peaks(mesh,d,steps))):
        start=LATE if f>32 and (idx+offset)%2 else EARLY
        snap=batch_info(mesh,d,f,(offset+idx)%4,base1 if start==EARLY else base2,peak,controls)
        snapshots.append(snap)
    tr={name:torch.cat([r[name] for r in snapshots]) for name in COLUMNS}
    assert all(torch.isfinite(a).all() for a in tr.values())
    return tr,comps


def prepare_job(job):
    group,first=group_for(job)
    assert group in ("fit","dev")
    mesh=Mesh()
    durations=[]
    files=[]
    t0=now()
    for f in list(shards(group))[first//B:first//B+4]:
        start=now()
        d=load_part(f)
        fetched=now()
        offset=int(f.stem.split("_")[-1])//B
        tr,comps=encode_cache(mesh,d,offset)
        computed=now()
        # Save on CPU to enable read-only mmap across all backbone/seed workers.
        x={k:v.cpu() for k,v in tr.items()}
        g=[{k:v.cpu() for k,v in frame.items()} for frame in comps]
        dest=cache_name(f)
        store(dest,dict(x=x,g=g,offset=offset))
        files.append(dict(name=dest.name,sha=digest(dest),bytes=dest.stat().st_size,
                          contexts=len(g),active=int(x["alive"].sum()),events=int(x["new"].sum())))
        durations.append(dict(prepare_s=fetched-start,compute_s=computed-fetched,copy_and_write_s=now()-computed))
        del d,tr,comps,x,g
    assert len(files)==4
    elapsed=now()-t0
    return dict(group=group,offset=first,files=files,seconds=elapsed,frames=64*len(FRAMES),duration=durations,
                labels_per_s=64*len(FRAMES)*E/elapsed,peak_mib=torch.cuda.max_memory_allocated()/2**20)


@torch.no_grad()
def load_set(mesh,backbone,group,max_shards=None):
    start=now()
    paths=list(shards(group))[:max_shards]
    all_rows=None
    io=0.
    for j,path in enumerate(paths):
        t0=now()
        data=pack(cache_name(path))
        count=len(FRAMES)*B
        samples=data["x"]
        if all_rows is None:
            n=count*len(paths)
            all_rows={k:torch.empty((n,*v.shape[1:]),device=mesh.device,dtype=v.dtype)
                      for k,v in samples.items()}
            all_rows["z"]=torch.empty((n,N,32),device=mesh.device,dtype=torch.float16)
        sl=slice(j*count,(j+1)*count)
        for k,v in samples.items():
            all_rows[k][sl].copy_(v)
        io+=now()-t0
        hist=History(mesh,backbone,19)
        for i,entry in enumerate(data["g"]):
            f=i+4
            select=f in FRAMES
            # Transfer all current fragment indices. Historical frames use their own mappings.
            comp=Components.__new__(Components)
            for k in GRAPH_FIELDS:
                setattr(comp,k,entry[k].to(mesh.device))
            comp.batch=B
            comp.n=len(comp.roots)
            if select:
                n=FRAMES.index(f)
                hist.origin=32 if f>32 and (n+data["offset"])%2 else 19
            out=hist.encoded(entry["input"].to(mesh.device),comp,f,select)
            if select:
                all_rows["z"][j*count+n*B:j*count+(n+1)*B].copy_(out[0])
        if (j+1)%8==0:
            print("cache",group,j+1,len(paths),round(now()-start,1),flush=True)
    assert torch.isfinite(all_rows["z"]).all()
    return all_rows,dict(ready_s=now()-start,load_s=io,n=len(all_rows["z"]))
