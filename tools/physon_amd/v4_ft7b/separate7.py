"""Disjoint confirmation of the FT7 development-side ablations. No tuning or training."""
import sys
import os
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
import core32 as C
from gate32 import W,S,R,read,digest,success,persist
from inputs7 import PRIORS,SEEDS,materials,load_core,FRAMES,store,weight,FAST,MEM,FA,FM
from datax import Reference,schedule,check_answer
from observer7 import Observer
from engine7 import Policy
from world4 import strict

F7,K7=map(Path,(os.environ["F7"],os.environ["K7"]))
PRIOR="068b2d6f343a2e3dc420833555bbeb0c646e46f654accbd8b60f929c4597c325"
MODES=("X","XB")
STUDY=("K","N","M","R","C","Q","I","Z")
TAGS=tuple(mode+"_"+k for mode in MODES for k in STUDY)
ORDER=(("main",0),("main",64),("main",128),("main",192),("low",0))
FIRST=(2600000,2610000)
GEN=(2026127201,2026127202)
NOISE=(2026127211,2026127212)


def original(full=False):
    seal=F7/"records/lock.json"
    assert digest(seal)==PRIOR
    q=read(seal)
    assert digest(FA/"records/fast.json")==FAST and digest(FM/"records/lock.json")==MEM
    for k,h in q["programs"].items():
        assert digest(F7/k)==h,k
    for k,h in q["refs"].items():
        assert digest(F7/"records"/k)==h,k
    if full:
        for k,h in q["weights"].items():
            assert digest(K7/"models"/k)==h
        for p in PRIORS:
            for s in SEEDS:
                assert digest(weight(p,s))==q["prior"][p][str(s)]
    return q


def networks(p,seed):
    q=original()
    fast=read(F7/"records/speed-r1/pilot7_101.json")["result"]["use_fast"]
    model=load_core(p,seed,fast)
    f=K7/f"models/{p}_{seed}.pt"
    assert digest(f)==q["weights"][f.name]
    x=Observer()
    x.load_state_dict(C.pack(f))
    return model,x.requires_grad_(False).eval().cuda(),Policy(**q["policies"][p])


def mapping(k,cfg):
    if k in ("K","N","M"):
        return k,cfg
    if k=="R":
        return "RISK",cfg
    if k=="C":
        return "RISK",replace(cfg,missed=0.,cut=2.)
    if k=="Q":
        return "RISK",replace(cfg,failure=0.)
    if k in ("I","Z"):
        return ("I" if k=="I" else "RESET"),replace(cfg,stiffness=0.)
    raise ValueError(k)


def seal():
    q=original(True)
    t=success("pilot",1)
    assert read(R/"pilot/probeB_101.json")["result"]["status"]=="PASS"
    assert not any((S/"data").iterdir()) and not any((S/"stats").iterdir())
    scripts={str(f.relative_to(W)):digest(f) for path in ("src","protocol") for f in (W/path).glob("*") if f.is_file()}
    persist("lock",dict(stage="FT7B",parent=PRIOR,programs=scripts,pilot=digest(R/"pilot/probeB_101.json"),
                        seeds=SEEDS,weights=q["weights"],policies=q["policies"],times=FRAMES,
                        starts=FIRST,configs=GEN,sensor=NOISE,low=2026127203,paths=TAGS,bootstrap=50000,rng=2026127250))
    print("FT7B SEALED",digest(R/"lock.json"),flush=True)


def check():
    q=read(R/"lock.json")
    assert q["parent"]==PRIOR and q["weights"]==original()["weights"]
    assert q["paths"]==list(TAGS) and q["pilot"]==digest(R/"pilot/probeB_101.json")
    for k,h in q["programs"].items():
        assert digest(W/k)==h,k
    return q


@torch.no_grad()
def generate(j):
    strict()
    check()
    g,start=ORDER[j]
    i=int(g=="low")
    cfg=schedule(GEN[i],64 if i else 256)
    if i:
        cfg["strain_rates"]=np.random.default_rng(2026127203).uniform(.018,.030,64).astype(np.float32)
    m=C.Mesh()
    solver=Reference(m)
    files=[]
    timing=[]
    for t in range(start,start+64,16):
        ids=np.arange(FIRST[i]+t,FIRST[i]+t+16)
        params={k:v[t:t+16] for k,v in cfg.items()}
        tick=C.now()
        d=solver.simulate_batch(ids,**params)
        done=C.now()
        mat=materials(ids,params)
        check_answer(m,d,dict(k=mat[:,:,0],crit=mat[:,:,1]))
        x=d["x"][:,::4].contiguous().cpu()
        v=d["v"][:,::4].contiguous().cpu()
        assert x.isfinite().all() and v.isfinite().all()
        noise=np.empty((16,4,C.N,2),np.float32)
        seen=np.empty((16,4,C.N),bool)
        probe=np.empty((16,4,C.E),bool)
        for a in range(16):
            rng=np.random.default_rng([NOISE[i],t+a])
            seen[a]=rng.random((4,C.N))<.6
            noise[a]=rng.normal(0.,.0008,(4,C.N,2))
            probe[a]=rng.random((4,C.E))<.5
        payload=dict(x=x,v=v,target=mat,mode=torch.as_tensor(params["load_modes"]).long(),
                     seen=torch.from_numpy(seen),noise=torch.from_numpy(noise),probe=torch.from_numpy(probe),
                     **{k:d[k].cpu().clone() for k in ("first","axis","rate","A","ramp")})
        copied=C.now()
        files.append(store(g,t,payload))
        timing.append(dict(solve_s=done-tick,copy_s=copied-done,write_s=C.now()-copied))
        del payload,d
    return dict(group=g,start=FIRST[i]+start,sensor=NOISE[i],config=GEN[i],files=files,timing=timing,
                modes=np.bincount(cfg["load_modes"][start:start+64],minlength=4).tolist(),work_units=64)


def panel():
    q=check()
    assert q["at"]<success("new",5)["registered"]
    files={}
    counts=np.zeros((2,4),int)
    for j,(group,start) in enumerate(ORDER):
        d=read(R/f"new/newB_{j}.json")["result"]
        i=int(j==4)
        assert d["start"]==FIRST[i]+start and d["group"]==group and d["sensor"]==NOISE[i]
        counts[i]+=d["modes"]
        for item in d["files"]:
            p=S/"data"/item["name"]
            assert p.name not in files and digest(p)==item["sha"]
            files[p.name]=item
    assert len(files)==20 and counts.tolist()==[[64]*4,[16]*4]
    persist("panel",dict(lock=digest(R/"lock.json"),files=files,modes=counts.tolist(),n=320))
    print("FT7B PANEL",digest(R/"panel.json"),flush=True)


if __name__=="__main__":
    assert __debug__
    {"seal":seal,"panel":panel,"check":check}[sys.argv[1]]()
