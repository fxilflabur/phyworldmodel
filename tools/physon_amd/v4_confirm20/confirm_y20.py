"""Disjoint anchors, new material namespace and guard receipts for independent replication."""
from pathlib import Path
import numpy as np
import sys
import torch
from gate32 import R,S,W,read,digest,persist,success
from import20 import C,strict,PRIMARY,KIT,previous_lock,sheets20,SPACE,DATA2,NUMBERS
from confirm14 import transfer,image_hash,write
from families20 import design,family,geometry,seedkey,frames,probe_images
from generate_r20 import record,DEV,TRAIN
from design_y20 import METHODS,GROUPS,SHARDS,SEEDS,RNG,ACTIONS
from stats_y20 import PRIMARY as HYPOTHESES

PHASES=dict(probe=1,prices=3,init=2,cache=226,pilot=2,fit=16,margin=16,finalp=24,tuneab=32,paired0=1,paired1=15)


def selection():
    old=previous_lock(True)
    for k,n in PHASES.items():
        success(k,n)
    models={}
    features={}
    for part in "AB":
        for seed in SEEDS:
            row=read(R/f"fit/fit{part}_{seed}.json")["result"]
            assert row["choice"]>=1 and row["best"]==min(v[1] for v in row["curve"])==row["curve"][row["choice"]-1][1]
            assert digest(S/"models"/row["name"])==row["sha"]
            models[row["name"]]=row["sha"]
        for i in range(DEV[part]+TRAIN[part]):
            q=record(part,i)
            assert q["source"]==("dev" if i<DEV[part] else "fit")
            assert digest(S/"work"/q["name"])==q["sha"]
            features[q["name"]]=q["sha"]
    assert len(models)==16 and len(features)==228
    optics=read(R/"optical.json")
    price=read(R/"costs.json")
    assert price["choices"]==digest(R/"choice.json") and optics["source"]==price["source"]=="cal"
    comparison=read(R/"feedback.json")
    chosen=comparison["best"]
    best=max((t for t in comparison["candidates"] if t["choice"][0]=="paired"),key=lambda t:t["score"])
    policy=dict(old["policy"],paired=best["choice"][1],chosen=chosen[0],field=optics["field"],terminal=optics["terminal"],dynamic=price["params"])
    persist("strategy",dict(policy=policy,weights=models,features=features,parent=PRIMARY,
            choices={k:digest(R/(k+".json")) for k in ("optical","choice","costs","feedback")}))
    print("STRATEGY",policy["field"],policy["terminal"],policy["dynamic"],chosen,policy["paired"],flush=True)


def lock():
    previous_lock(True)
    assert not any((S/"data").iterdir()) and not any((S/"stats").iterdir())
    z=read(R/"strategy.json")
    success("check",6)
    for k in "ABP":
        for j in (101,102):
            q=read(R/f"check/check{k}_{j}.json")["result"]
            assert q["status"]=="PASS" and q["source"]=="dev" and q["strategy"]==digest(R/"strategy.json")
    for k,v in z["weights"].items():
        assert v==digest(S/"models"/k)
    src={str(p.relative_to(W)):digest(p) for a in ("src","protocol") for p in (W/a).glob("*") if p.is_file()}
    assert all("src/"+k+".py" in src for k in ("execute_y20","stats_y20","design_y20","routes_y20"))
    persist("lock",dict(parent=PRIMARY,package=KIT,programs=src,weights=z["weights"],policy=z["policy"],
           strategy=digest(R/"strategy.json"),primary=HYPOTHESES,arms=METHODS,sizes=GROUPS,shards=SHARDS,
           seeds=SEEDS,space=SPACE,material=[NUMBERS,DATA2],draws=50000,random=RNG))
    print("NEW LOCK",digest(R/"lock.json"),len(src),flush=True)


def sealed():
    z=read(R/"lock.json")
    assert z["parent"]==PRIMARY and digest(R/"strategy.json")==z["strategy"]
    assert all(digest(W/k)==h for k,h in z["programs"].items())
    return z


def inputs(part,d,geom,g,j):
    if part=="P":
        return None,"file"
    rig=geom[1]
    shots=probe_images(rig,d,part,g,j)
    if part=="B":
        return shots,image_hash(shots)
    seq=frames(rig,d,g,j)
    return (shots,seq),image_hash(shots+seq["still"]+seq["kick"])


@torch.no_grad()
def generate(part,index):
    strict()
    sealed()
    g,j=SHARDS[part][index]
    info={}
    start=C.now()
    if part=="P":
        d=sheets20.sheet(g,j*64)
        geom=None
        n=64
        info["layout"]=np.bincount(d["mode"].cpu().numpy(),minlength=4).tolist()
    else:
        n=32
        code,condition=design(part,g,j)
        geom=geometry(code)
        m,rig,cut=geom
        d=family(m,part,g,j,n,part=="B",cut)
        assert not torch.equal(d["field"][::2],d["field"][1::2])
        info.update(shape=list(m.shape),edges=len(m.edges),probe=float(d["probe_residual"].max()),
            seed=seedkey(part,g,j),twins=True,condition=condition)
        if part=="A":
            time=d["shock"][::2,0]
            if g=="late":
                assert time.min()>=84 and time.max()<=95
            info["counts"]=np.bincount(time.cpu().numpy()//16,minlength=6).tolist()
        else:
            info["contacts"]={k:int((d[k]["hit"]<=160).sum()) for k in ACTIONS}
    prep=C.now()
    _,h=inputs(part,d,geom,g,j)
    active=C.now()
    item=write(part,index,"retest",d)
    return dict(part=part,index=index,group=g,j=j,n=n,info=info,file=item,input_hash=h,
                generation=prep-start,sensors=active-prep,write=C.now()-active,work_units=64)


def panel():
    q=sealed()
    job=success("new",sum(len(v) for v in SHARDS.values()))
    assert job["registered"]>q["at"]
    sizes={}
    items={}
    used=set()
    for part,shards in SHARDS.items():
        counts={}
        modes={}
        for i,(g,j) in enumerate(shards):
            r=read(R/f"new/new{part}_{i}.json")["result"]
            assert (r["part"],r["group"],r["j"],r["index"])==(part,g,j,i)
            f=r["file"]
            assert f["name"] not in items and f["sha"]==digest(S/"data"/f["name"])
            items[f["name"]]=f
            counts[g]=counts.get(g,0)+r["n"]
            if part=="P":
                modes[g]=modes.get(g,np.zeros(4,int))+r["info"]["layout"]
            else:
                assert r["info"]["seed"] not in used and r["info"]["twins"] and r["info"]["probe"]<2.e-5
                used.add(r["info"]["seed"])
        assert counts==GROUPS[part]
        if part=="P":
            assert all(modes[g].tolist()==[n//4]*4 for g,n in counts.items())
        sizes[part]=counts
    n=sum(sum(z.values()) for z in sizes.values())
    assert n==2624 and len(items)==61
    persist("panel",dict(files=items,sizes=sizes,independent=n,lock=digest(R/"lock.json")))
    print("PANEL",n,len(items),digest(R/"panel.json"),flush=True)


def fetch(part,index):
    q=read(R/"panel.json")
    f=S/f"data/retest{part}_{index}.pt"
    assert q["lock"]==digest(R/"lock.json") and digest(f)==q["files"][f.name]["sha"]
    return transfer(C.pack(f),"cuda")


if __name__=="__main__":
    {"select":selection,"lock":lock,"panel":panel,"check":sealed}[sys.argv[1]]()
