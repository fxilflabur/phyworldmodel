"""New sources used only if the two-seed FT7C development gate passed."""
import sys
import os
from pathlib import Path
import numpy as np
import torch
import core32 as C
from gate32 import W,S,R,read,digest,success,persist
from inputs7 import SEEDS,FRAMES,materials,store
from datax import Reference,schedule,check_answer
from world4 import strict
from separate7 import original,PRIOR,ORDER
from history7 import BRANCHES

FIRST=(2700000,2710000)
GEN=(2026127301,2026127302)
NOISE=(2026127311,2026127312)
TAGS=tuple(c+"_"+k for c in ("X","XB") for k in ("K","I","M",*BRANCHES))
DEP=Path(os.environ["F7B"])/"src/separate7.py"


def seal():
    parent=original(True)
    success("pilot",1)
    success("screen",2)
    success("expand",6)
    success("test",1)
    assert read(R/"decision.json")["expand"] and read(R/"test/trialC_101.json")["result"]["status"]=="PASS"
    assert not any((S/"data").iterdir()) and not any((S/"stats").iterdir())
    weights={}
    for seed in SEEDS:
        k="screen" if seed<103 else "expand"
        model=read(R/k/f"fitC_{seed}.json")["result"]
        path=S/f"models/Heads_{seed}.pt"
        assert model["parent"]==parent["weights"][f"FT2_{seed}.pt"] and digest(path)==model["hash"]
        assert model["best"]==min(row["dev"] for row in model["trace"])
        weights[path.name]=model["hash"]
    scripts={str(f.relative_to(W)):digest(f) for path in ("src","protocol") for f in (W/path).glob("*") if f.is_file()}
    persist("lock",dict(stage="FT7C",parent=PRIOR,programs=scripts,pilot=digest(R/"test/trialC_101.json"),
                        decision=digest(R/"decision.json"),dependency=digest(DEP),seeds=SEEDS,weights=weights,
                        policy=parent["policies"]["FT2"],times=FRAMES,starts=FIRST,configs=GEN,sensor=NOISE,
                        low=2026127303,paths=TAGS,bootstrap=50000,rng=2026127350))
    print("FT7C SEALED",digest(R/"lock.json"),flush=True)


def check():
    q=read(R/"lock.json")
    assert q["parent"]==PRIOR and q["policy"]==original()["policies"]["FT2"]
    assert q["paths"]==list(TAGS) and q["decision"]==digest(R/"decision.json") and q["dependency"]==digest(DEP)
    for k,h in q["programs"].items():
        assert digest(W/k)==h
    return q


@torch.no_grad()
def generate(j):
    strict()
    check()
    g,start=ORDER[j]
    i=int(g=="low")
    cfg=schedule(GEN[i],64 if i else 256)
    if i:
        cfg["strain_rates"]=np.random.default_rng(2026127303).uniform(.018,.030,64).astype(np.float32)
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
        d=read(R/f"new/newC_{j}.json")["result"]
        i=int(j==4)
        assert d["start"]==FIRST[i]+start and d["group"]==group and d["sensor"]==NOISE[i]
        counts[i]+=d["modes"]
        for item in d["files"]:
            p=S/"data"/item["name"]
            assert p.name not in files and digest(p)==item["sha"]
            files[p.name]=item
    assert len(files)==20 and counts.tolist()==[[64]*4,[16]*4]
    persist("panel",dict(lock=digest(R/"lock.json"),files=files,modes=counts.tolist(),n=320))
    print("FT7C PANEL",digest(R/"panel.json"),flush=True)


if __name__=="__main__":
    assert __debug__
    {"seal":seal,"panel":panel,"check":check}[sys.argv[1]]()
