"""Freeze all choices before drawing independent cases. Stage hashes stay immutable."""
import sys
from pathlib import Path
import numpy as np
import torch
from gate32 import W,S,R,digest,read,persist,success
from parents20 import C,ancestors,FIELD,LOCK,PACKAGE,SEEDS,strict
from confirm14 import write,transfer,image_hash
from journal20 import CONFIGS,PRIOR_PHASES
from families20 import SPACE,design,geometry,family,probe_images,frames,seedkey
from sheets20 import sheet,DATA2,IDS
from layout20 import SHARDS,GROUPS,METHODS,ACTIONS,RNG
from stats20 import PRIMARY


def lock():
    ancestors(True)
    assert not any((S/"data").iterdir()) and not any((S/"stats").iterdir())
    settings=read(R/"strategy.json")
    for phase,n in dict(PRIOR_PHASES,guard=6,empty=2).items():
        success(phase,n)
    for k in CONFIGS:
        assert digest(R/(k+".json"))==settings["choices"][k]
    for part in "ABP":
        for seed in (101,102):
            test=read(R/f"guard/guard{part}_{seed}.json")["result"]
            assert test["status"]=="PASS" and test["source"]=="dev" and test["audit"]["matched"]
            assert test["policy"]==digest(R/"strategy.json")
        if part in "AB":
            empty=read(R/f"empty/audit{part}_103.json")["result"]
            assert empty["empty"] and empty["matched"] and empty["strategy"]==digest(R/"strategy.json")
    assert len(settings["weights"])==40 and len(settings["features"])==382
    for name,h in settings["weights"].items():
        assert digest(S/"models"/name)==h
    programs={str(p.relative_to(W)):digest(p) for k in ("src","protocol") for p in (W/k).glob("*") if p.is_file()}
    for name in ("stats20","layout20","routes20","seal20","score20","mechanics20","reconcile20"):
        assert f"src/{name}.py" in programs
    assert settings["policy"]["volume"][0]=="residual"
    persist("lock",dict(parents=[FIELD,LOCK,PACKAGE],programs=programs,policy=settings["policy"],
             strategy=digest(R/"strategy.json"),weights=settings["weights"],random=RNG,sizes=GROUPS,
             seeds=SEEDS,grid=SPACE,material=[IDS,DATA2],shards=SHARDS,methods=METHODS,
             primary=PRIMARY,actions=ACTIONS,draws=50000))
    print("FROZEN",digest(R/"lock.json"),len(programs),flush=True)


def sealed():
    data=read(R/"lock.json")
    assert digest(R/"strategy.json")==data["strategy"]
    assert all(digest(W/k)==h for k,h in data["programs"].items())
    assert data["parents"]==[FIELD,LOCK,PACKAGE]
    return data


def inputs(part,d,geom,g,j):
    if part=="P":
        # The entire file is pinned, and its packet masks are re-created in the sensor adapter.
        return None,"file"
    rig=geom[1]
    poses=probe_images(rig,d,part,g,j)
    if part=="B":
        return poses,image_hash(poses)
    views=frames(rig,d,g,j)
    return (poses,views),image_hash(poses+views["still"]+views["kick"])


@torch.no_grad()
def generate(part,index):
    assert part in "ABP"
    strict()
    sealed()
    begin=C.now()
    group,j=SHARDS[part][index]
    info={}
    if part=="P":
        d=sheet(group,j*64)
        geom=None
        info.update(layout=np.bincount(d["mode"].cpu().numpy(),minlength=4).tolist())
        n=64
    else:
        code,noise=design(part,group,j)
        geom=geometry(code)
        m,rig,cut=geom
        d=family(m,part,group,j,32,part=="B",cut)
        assert not torch.equal(d["field"][::2],d["field"][1::2])
        info.update(grid=list(m.shape),sites=len(m.core),edges=len(m.edges),visible=len(m.faces),removed=m.n-cut.n,
                    probe=float(d["probe_residual"].max()),noise=noise,random=seedkey(part,group,j),paired=True,assays=192)
        if part=="A":
            t=d["shock"][::2,0]
            assert t.min()>0 and t.max()<96
            info.update(histogram=np.bincount(t.cpu().numpy()//16,minlength=6).tolist())
        else:
            info.update(impacts={k:int((d[k]["hit"]<=160).sum()) for k in ACTIONS})
        n=32
    prep=C.now()
    _,stamp=inputs(part,d,geom,group,j)
    ready=C.now()
    item=write(part,index,"transfer",d)
    return dict(part=part,index=index,group=group,j=j,n=n,file=item,input_hash=stamp,info=info,
                generation=prep-begin,sensors=ready-prep,write=C.now()-ready,work_units=64)


def panel():
    seal=sealed()
    count=sum(len(SHARDS[k]) for k in "ABP")
    q=success("new",count)
    assert q["registered"]>seal["at"]
    collected={}
    sizes={}
    random=set()
    for k in "ABP":
        sizes[k]={}
        modes={}
        for i,(g,j) in enumerate(SHARDS[k]):
            r=read(R/f"new/new{k}_{i}.json")["result"]
            assert (r["part"],r["index"],r["group"],r["j"])==(k,i,g,j)
            f=r["file"]
            assert f["name"] not in collected and digest(S/"data"/f["name"])==f["sha"]
            collected[f["name"]]=f
            sizes[k][g]=sizes[k].get(g,0)+r["n"]
            if k=="P":
                modes[g]=modes.get(g,np.zeros(4,dtype=int))+r["info"]["layout"]
            else:
                assert r["info"]["random"] not in random
                random.add(r["info"]["random"])
                assert r["info"]["paired"] and r["info"]["probe"]<2.e-5
            if k=="B":
                assert r["info"]["impacts"]==dict(strike=64,side=64,twist=0,cycle=0,notch=64)
        assert sizes[k]==GROUPS[k]
        if k=="P":
            for g,v in modes.items():
                assert v.tolist()==[GROUPS[k][g]//4]*4
    independent=sum(sum(g.values()) for g in sizes.values())
    assert independent==2752 and count==73
    persist("panel",dict(files=collected,independent=independent,sizes=sizes,lock=digest(R/"lock.json")))
    print("PANEL",count,independent,sum(f["bytes"] for f in collected.values()),digest(R/"panel.json"),flush=True)


def fetch(part,index):
    f=S/f"data/transfer{part}_{index}.pt"
    z=read(R/"panel.json")
    assert z["lock"]==digest(R/"lock.json") and digest(f)==z["files"][f.name]["sha"]
    return transfer(C.pack(f),"cuda")


if __name__=="__main__":
    {"lock":lock,"check":sealed,"panel":panel}[sys.argv[1]]()
