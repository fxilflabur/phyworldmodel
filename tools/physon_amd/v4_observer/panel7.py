"""Seal before creation. Keep untouched scenarios independent of all previous panels."""
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import core32 as C
from gate32 import R,S,W,read,digest,success,persist
from datax import schedule,Reference,check_answer
from inputs7 import PRIORS,SEEDS,SENSOR,SIZES,FRAMES,check_priors,materials,compress,store
from world4 import strict
from calibrate7 import choice,asdict,calibration_files

GROUPS=("main","low","stress")
GEN=(2026127101,2026127102,2026127103)
FIRST=(2500000,2510000,2520000)
SIGMA=(.25,.25,.35)
TAGS=("OPEN","X_K","X_N","X_I","X_M","X_LAST","XB_K","XB_N","XB_I","XB_M","XB_LAST")
RUNS=[(g,i) for g in GROUPS for i in range(0,SIZES[g],64)]
PAIRINGS=(("M","K"),("M","N"),("M","I"),("M","LAST"),("M","OPEN"),("K","OPEN"),("N","K"),("I","N"))


def lock():
    for name,n in (("speed-r1",1),("gain",16),("profile",1),("train",16),("guard",2)):
        success(name,n)
    assert calibration_files()==read(R/"fusion.json")["mapping"]
    assert not any((S/"data").iterdir()) and not any((S/"stats").iterdir())
    for seed in SEEDS[:2]:
        rec=read(R/f"guard/guard7_{seed}.json")["result"]
        assert rec["status"]=="PASS" and rec["source"]=="dev"
    priors=check_priors()
    trained={}
    for p in PRIORS:
        for s in SEEDS:
            q=read(R/f"train/train{p}_{s}.json")["result"]
            file=S/f"models/{p}_{s}.pt"
            assert q["parent"]==priors[p][str(s)] and q["hash"]==digest(file)
            assert q["epochs"]==12 and q["best"]==min(v["dev"] for v in q["trace"])
            trained[file.name]=q["hash"]
    assert len(set(trained.values()))==16
    scripts={str(f.relative_to(W)):digest(f) for path in ("src","protocol") for f in (W/path).glob("*") if f.is_file()}
    refs={name:digest(R/name) for name in ("prepared.json","sources.json","gain.json","fusion.json",
                                          "speed-r1/pilot7_101.json","profile/profile7_101.json")}
    persist("lock",dict(stage="FT7",prior=priors,weights=trained,seeds=SEEDS,programs=scripts,refs=refs,
                        policies={p:asdict(choice(p)) for p in PRIORS},groups=GROUPS,sizes=[SIZES[g] for g in GROUPS],
                        configs=GEN,start=FIRST,sigma=SIGMA,sensors=SENSOR,frames=FRAMES,low=2026127104,
                        paths=TAGS,comparisons=PAIRINGS,boot=50000,rng=2026127150,origins=[32,48,64]))
    print("FT7 SEALED",digest(R/"lock.json"),len(scripts),len(trained),flush=True)


def check(full=False):
    q=read(R/"lock.json")
    assert q["stage"]=="FT7" and q["paths"]==list(TAGS)
    for key,h in q["programs"].items():
        assert digest(W/key)==h,key
    for key,h in q["refs"].items():
        assert digest(R/key)==h,key
    if full:
        assert check_priors()==q["prior"]
        for file,h in q["weights"].items():
            assert digest(S/"models"/file)==h
    return q


@torch.no_grad()
def generate(job):
    strict()
    check()
    g,start=RUNS[job]
    group=GROUPS.index(g)
    config=schedule(GEN[group],SIZES[g])
    if g=="low":
        config["strain_rates"]=np.random.default_rng(2026127104).uniform(.018,.030,64).astype(np.float32)
    m=C.Mesh()
    sim=Reference(m)
    modes=np.zeros(4,dtype=int)
    files=[]
    pending=[]
    timing=[]
    t0=C.now()
    with ThreadPoolExecutor(2) as pool:
        for j in range(start,start+64,16):
            if len(pending)>=2:
                files.append(pending.pop(0).result())
            params={k:v[j:j+16] for k,v in config.items()}
            ids=FIRST[group]+np.arange(j,j+16)
            t=C.now()
            d=sim.simulate_batch(ids,hetero=SIGMA[group],**params)
            mid=C.now()
            mat=materials(ids,params,SIGMA[group])
            check_answer(m,d,dict(k=mat[:,:,0],crit=mat[:,:,1]))
            modes+=np.bincount(params["load_modes"],minlength=4)
            payload=compress(d,mat,params["load_modes"],g,j)
            timing.append(dict(compute=mid-t,check_transfer=C.now()-mid))
            pending.append(pool.submit(store,g,j,payload))
            del payload,d
        files.extend(task.result() for task in pending)
    return dict(start=int(FIRST[group]+start),offset=start,group=g,sigma=SIGMA[group],config=GEN[group],
                modes=modes.tolist(),sensor=SENSOR[g],timing=timing,files=files,work_units=64,wall=C.now()-t0)


def seal_inputs():
    rec=check(True)
    q=success("new",7)
    assert rec["at"]<q["registered"]
    files={}
    loads=np.zeros((3,4),int)
    ids=set()
    for job,(g,start) in enumerate(RUNS):
        r=read(R/f"new/new7_{job}.json")["result"]
        i=GROUPS.index(g)
        assert r["group"]==g and r["offset"]==start and r["start"]==FIRST[i]+start
        assert r["sensor"]==SENSOR[g] and r["sigma"]==SIGMA[i]
        ids.update(range(r["start"],r["start"]+64))
        loads[i]+=r["modes"]
        for item in r["files"]:
            f=S/"data"/item["name"]
            assert f.name not in files and digest(f)==item["sha"] and f.stat().st_size==item["size"]
            files[f.name]=item
    assert len(files)==28 and len(ids)==448 and loads.tolist()==[[64]*4,[16]*4,[32]*4]
    persist("panel",dict(count=448,lock=digest(R/"lock.json"),loads=loads.tolist(),files=files))
    print("FT7 PANEL",digest(R/"panel.json"),loads.tolist(),flush=True)


if __name__=="__main__":
    assert __debug__
    {"lock":lock,"panel":seal_inputs,"check":check}[sys.argv[1]]()
