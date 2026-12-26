"""Read parent training sources; reencode the matched-damage alternative without changing them."""
import numpy as np
import torch
import core32 as C
from datax import parent,S32
from regions32 import Components,History,observed,pooled,program
from samples32 import FRAMES,GRAPH_FIELDS

DAMAGE_COLUMNS=(7,8,9,11,12,13,14,23,28)
REST=tuple(k for k in range(50) if k not in DAMAGE_COLUMNS)


def align(m,d,c,frame,at):
    obs=observed(m,c,d,frame)
    def damage(f):
        if f<=at:
            return d["damage"][:,4*f].float()
        return torch.where(d["first"]>f*4,d["damage"][:,4*at].float(),1.)
    hist=[damage(t) for t in (frame,frame-1,frame-4)]
    obs.update(damage=hist[0],dd=hist[0]-hist[1],dd4=hist[0]-hist[2])
    return obs


def cache_view(m,entry):
    g=Components.__new__(Components)
    for k in GRAPH_FIELDS:
        setattr(g,k,entry[k].to(m.device))
    g.batch=16
    g.n=len(g.roots)
    g.m=m
    return g


def modified(m,entry,d,c,f,at,check=False):
    if f<=at:
        return entry["input"].to(m.device)
    obs=align(m,d,c,f,at)
    g=Components(m,obs["alive"])
    assert g.n==len(entry["roots"])
    if check:
        for key in ("region","roots","fr","to"):
            assert torch.equal(getattr(g,key),entry[key].to(m.device))
    x=pooled(obs,g)
    prior=entry["input"].to(m.device)
    if check:
        assert torch.allclose(x[:,REST],prior[:,REST],atol=2.e-4,rtol=.0002)
    z=prior.clone()
    z[:,DAMAGE_COLUMNS]=x[:,DAMAGE_COLUMNS]
    return z


def verify_inputs():
    # Pin the exact source set once before fitting, then use read-only mmap caches.
    index=parent()["train_data"]
    records={}
    for split,n in (("fit",512),("dev",64)):
        for i in range(0,n,16):
            for folder,file in (("work","cache_"),("data","")):
                f=S32/folder/f"{file}{split}_{i:04d}.pt"
                assert C.digest(f)==index[f.name]
                records[f.name]=index[f.name]
    return records


@torch.no_grad()
def data_for(m,net,split,nshard=None,matched=False):
    assert split in ("fit","dev")
    nsrc=512 if split=="fit" else 64
    count=nsrc//16 if nshard is None else nshard
    n=16*len(FRAMES)*count
    assert 0<count<=nsrc//16
    t0=C.now()
    rows={}
    ready=0.
    modified_frames=0
    offsets=[]
    for i in range(count):
        t=C.now()
        key=f"{split}_{i*16:04d}.pt"
        cache=C.pack(S32/"work"/("cache_"+key))
        assert cache["offset"]==i
        if matched:
            d=C.load_part(S32/"data"/key,keep=("x","first","damage","axis","ramp","rate","A"))
            c=program(m,d)
        if not rows:
            rows={k:torch.empty((n,*v.shape[1:]),device=m.device,dtype=v.dtype) for k,v in cache["x"].items()}
            rows["z"]=torch.empty((n,C.N,32),device=m.device,dtype=torch.float16)
        size=16*len(FRAMES)
        for k,v in cache["x"].items():
            rows[k][i*size:(i+1)*size].copy_(v)
        ready+=C.now()-t
        histories={19:History(m,net,19)}
        if matched:
            histories[32]=History(m,net,32)
        for j,entry in enumerate(cache["g"]):
            f=j+4
            need=f in FRAMES
            k=FRAMES.index(f) if need else -1
            origin=32 if f>32 and (k+i)%2 else 19
            g=cache_view(m,entry)
            for at,hist in histories.items():
                take=need and (at==origin or not matched)
                if take:
                    hist.origin=origin
                if matched:
                    x=modified(m,entry,d,c,f,at,check=(i==0 and f in (21,34,44)))
                    if f>at:
                        modified_frames+=1
                else:
                    x=entry["input"].to(m.device)
                results=hist.encoded(x,g,f,take)
                if take:
                    sl=slice(i*size+k*16,i*size+(k+1)*16)
                    rows["z"][sl].copy_(results[0])
                    offsets.append(sl.start)
        if (i+1)%8==0:
            print("CACHE",split,matched,i+1,count,round(C.now()-t0,3),flush=True)
    assert offsets==list(range(0,n,16))
    assert torch.isfinite(rows["z"]).all()
    return rows,dict(n=n,matched=matched,transfer_s=ready,total_s=C.now()-t0,changed_frames=modified_frames)
