"""Separate test generation and scoring. The reference solver cannot be called by a predictor."""
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
from gate32 import W,S,R,digest,read,success,persist
from origin17 import check,strict,Mesh3,C,pictures,PARENT,RETEST,KIT,SEEDS
from confirm14 import transfer,write,image_hash
from plan17 import DATA2,SIZES,IDS,ARMS,STEPS,SOURCES,SPLITS,RNG,jobs
from datax import Reference,check_answer,schedule
from inputs7 import materials
from families import make15,make16,NAMESPACE
from matter16 import Interior
from probe16 import assay,expose,sensor_seed,PULSE
from rig13 import Rig,ImageSet


def lock():
    check(True)
    for phase,n in (("base",3),("init",3),("cache",98),("pilot",3),("fit",24),("tune0",3),
                    ("tune",46),("budget",16),("test-r1",2),("speed",2)):
        success(phase,n)
    prev=read(R/"test/queue.json")
    assert {v["name"] for v in prev["jobs"] if v["status"]=="failed"}=={"test15_101","test15_102"}
    assert not any((S/"data").iterdir()) and not any((S/"stats").iterdir())
    old=read(R/"strategy.json")
    new=read(R/"price.json")
    assert new["split"]=="cal" and new["reference"]==digest(R/"strategy.json")
    for stage in (15,16,17):
        for seed in (101,102):
            phase="test-r1" if stage==15 else "test"
            row=read(R/phase/f"test{stage}_{seed}.json")["result"]
            assert row["status"]=="PASS" and row["source"]=="dev" and row["price"]==digest(R/"price.json")
    assert len(old["weights"])==48 and len(old["features"])==101
    for source,items in (("models",old["weights"]),("work",old["features"])):
        for name,h in items.items():
            assert digest(S/source/name)==h
    programs={str(p.relative_to(W)):digest(p) for k in ("src","protocol") for p in (W/k).glob("*") if p.is_file()}
    policy=dict(old["settings"],coarse=old["settings"]["17"])
    policy["17"]=new["settings"]
    for stage in (16,17):
        result=read(R/f"speed/speed{stage}_101.json")["result"]
        if result["enable"]:
            assert all(v.get("equal",all(v.get("matched",{}).values())) for v in result["rows"])
        policy[f"share{stage}"]=result["enable"]
    persist("lock",dict(parents=[PARENT,RETEST,KIT],programs=programs,weights=old["weights"],
          strategy=digest(R/"strategy.json"),price=digest(R/"price.json"),policy=policy,arms=ARMS,steps=STEPS,
          seeds=SEEDS,material=[IDS,DATA2],simulation=NAMESPACE,random=RNG,counts=SIZES,sources=SOURCES,draws=50000))
    print("LOCK",digest(R/"lock.json"),policy,flush=True)


def sealed():
    z=read(R/"lock.json")
    assert z["strategy"]==digest(R/"strategy.json") and z["price"]==digest(R/"price.json")
    assert all(digest(W/k)==h for k,h in z["programs"].items())
    assert z["parents"]==[PARENT,RETEST,KIT]
    return z


def sheet(group,i):
    j=SPLITS.index(group)
    config=schedule(DATA2+j,SIZES[j])
    if group=="low":
        config["strain_rates"]=np.random.default_rng(DATA2+3).uniform(.018,.030,64).astype(np.float32)
    sigma=.35 if group=="stress" else .25
    m=C.Mesh()
    sim=Reference(m)
    pieces=[]
    for start in range(i,i+64,16):
        params={k:v[start:start+16] for k,v in config.items()}
        ids=IDS[j]+np.arange(start,start+16)
        d=sim.simulate_batch(ids,hetero=sigma,**params)
        mat=materials(ids,params,sigma)
        check_answer(m,d,dict(k=mat[...,0],crit=mat[...,1]))
        assert torch.equal(torch.einsum("nj,bkj->bnk",m.ref,d["A"]),d["axis"])
        val={k:d[k].cpu().clone() for k in ("A","axis","rate","ramp")}
        val.update(true_k=mat[...,0].contiguous().cpu(),x=d["x"][:,::4].contiguous().cpu(),v=d["v"][:,::4].contiguous().cpu(),first=d["first"].cpu(),
                   mode=torch.tensor(params["load_modes"]))
        pieces.append(val)
    ans={k:torch.cat([q[k] for q in pieces]).cuda() for k in pieces[0]}
    noise=np.empty((64,4,C.N,2),np.float32)
    seen=np.empty((64,4,C.N),bool)
    probe=np.empty((64,4,C.E),bool)
    for k in range(64):
        rng=np.random.default_rng([DATA2+10+j,i+k])
        seen[k]=rng.random((4,C.N))<(.4 if group=="stress" else .6)
        noise[k]=rng.normal(0.,.0016 if group=="stress" else .0008,(4,C.N,2))
        probe[k]=rng.random((4,C.E))<.5
    ans.update(noise=torch.as_tensor(noise,device="cuda"),seen=torch.as_tensor(seen,device="cuda"),
               probe=torch.as_tensor(probe,device="cuda"))
    return ans



def images16(d,rig,g,start):
    study=[]
    for j,t in enumerate(PULSE):
        p=expose(rig,d["acquisition"][:,j].contiguous(),t,sensor_seed(g,start)+j,g=="stress")
        if g=="miss":
            p=ImageSet(t,torch.zeros_like(p.rgb),torch.zeros_like(p.z))
        study.append(p)
    return study


def inputs(stage,d,rig,group,start):
    if stage==17:
        return None,"none"
    frames=pictures(rig,d["truth"],stage,group,start)
    if stage==15:
        return frames,image_hash(frames)
    probe=images16(d,rig,group,start)
    return (probe,frames),image_hash(probe+frames)


@torch.no_grad()
def generate(stage,j):
    strict()
    sealed()
    g,i=SOURCES[stage][j]
    begin=C.now()
    info={}
    if stage in (15,16):
        m=Mesh3("cuda")
        rig=Rig(m)
        if stage==15:
            d=make15(m,g,i,64)
        else:
            d=make16(m,g,i,32)
            geometry=Interior(m)
            state,residual=assay(geometry,d["prior"],None,d["material"],d["gap"])
            d["acquisition"]=torch.stack(state,1)
            assert all(torch.equal(v[::2],v[1::2]) for v in d["prior"].values())
            assert (d["material"][::2]!=d["material"][1::2]).any(1).all()
            info.update(nondestructive=True,probe_worlds=192,probe_residual=float(residual.max()),
                        twins=True,mean_gaps=float(d["gap"].float().sum(1).mean()))
        mid=C.now()
        _,h=inputs(stage,d,rig,g,i)
        info.update(hit=int((d["truth"]["hit"]<=160).sum()),
                    new_breaks=int(((d["truth"]["first"]>0)&(d["truth"]["first"]<=160)).sum()))
        assert info["hit"]==(0 if g=="miss" else 64)
        labels=d["layout"]
    else:
        d=sheet(g,i)
        labels=d["mode"]
        mid=C.now()
        h="none"
        info.update(material_start=IDS[SPLITS.index(g)]+i)
    captured=C.now()
    item=write(stage,j,"field",d)
    return dict(stage=stage,group=g,start=i,count=len(labels),file=item,work_units=64,source=h,
        layout=np.bincount(labels.cpu().numpy(),minlength=6).tolist(),prepare=mid-begin,sensor_s=captured-mid,
        write_s=C.now()-captured,**info)


def panel():
    q=sealed()
    pending=success("new",sum(map(len,SOURCES.values())))
    assert pending["registered"]>q["at"]
    data={}
    totals={}
    for stage,items in SOURCES.items():
        groups={}
        for j,(g,i) in enumerate(items):
            r=read(R/f"new/new{stage}_{j}.json")["result"]
            assert (r["stage"],r["group"],r["start"])==(stage,g,i)
            assert r["count"]==(32 if stage==16 else 64)
            if stage==16:
                assert r["twins"] and r["nondestructive"]
            meta=r["file"]
            assert meta["name"] not in data and digest(S/"data"/meta["name"])==meta["sha"]
            data[meta["name"]]=meta
            groups[g]=groups.get(g,np.zeros(6,dtype=int))+np.array(r["layout"])
        for g,counts in groups.items():
            n={"main":256,"miss":64,"low":64,"stress":128}[g]
            assert counts.tolist()==([0,0,0,0,64,64] if g=="stress" and stage!=17 else [n//4]*4+[0,0])
        totals[stage]={k:a.tolist() for k,a in groups.items()}
    persist("panel",dict(files=data,layout=totals,independent=1344,worlds=1792,lock=digest(R/"lock.json")))
    print("INDEPENDENT",len(data),sum(q["bytes"] for q in data.values()),flush=True)


def fetch(stage,j):
    f=S/f"data/field{stage}_{j}.pt"
    x=read(R/"panel.json")
    assert x["lock"]==digest(R/"lock.json") and x["files"][f.name]["sha"]==digest(f)
    return transfer(C.pack(f),"cuda")


if __name__=="__main__":
    phase=sys.argv[1]
    if phase in ("new","score"):
        import pool14
        pool14.matrix=jobs
        pool14.run(phase)
    else:
        {"lock":lock,"panel":panel,"check":sealed}[phase]()
