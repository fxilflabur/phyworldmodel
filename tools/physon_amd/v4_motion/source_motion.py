"""Lock the full-network missing-measurement comparison before generating a disjoint 320-case panel."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import numpy as np
import torch
from gate32 import R,S,W,read,digest,success,persist
import core32 as C
from datax import Reference,schedule,FIELDS,join,material,check_answer
from inputs4 import pins
from world4 import strict
from controls4 import FW,WS,FT
from train_motion import F5,K5,PRIOR,previous

GENERATORS=(2026124301,2026124302)
FIRST=(2400000,2410000)
SIZES=(256,64)
SIGMAS=(.25,.25)
SEEDS=tuple(range(101,109))
TAGS=("full","raw","fill","all","fill_ste","all_ste")
PARENT="a471e573786758f9f1499c539a4d43293acb9c7c2ff24297b3ed059c1b3b4ed8"


def freeze():
    pins()
    assert digest(FW/"records/frozen.json")==PARENT and digest(F5/"records/lock.json")==PRIOR
    parent=read(FW/"records/frozen.json")
    for file,h in read(F5/"records/lock.json")["programs"].items():
        assert digest(F5/file)==h
    success("pilot",1)
    success("adapt",8)
    success("train",16)
    p=read(R/"pilot/pilotAll_101.json")["result"]
    assert p["status"]=="PASS" and p["guard"]["hidden"] and p["guard"]["replay"]
    model={}
    for seed in SEEDS:
        raw=parent["weights"][f"refit_STE_{seed}.pt"]
        assert raw==digest(WS/f"models/refit_STE_{seed}.pt")
        prev=digest(previous(seed))
        for task,key in (("adapt/fitAll","all"),("train/freeFill","fill_ste"),("train/freeAll","all_ste")):
            t=read(R/f"{task}_{seed}.json")["result"]["model"]
            assert t["trainable"]==43060 and t["name"]==key and t["seed"]==seed
            assert t["best"]==min(r["dev"] for r in t["history"])
            assert t["prior"]==(raw if key=="all" else prev if key=="fill_ste" else model[f"all_{seed}.pt"])
            f=S/f"models/{key}_{seed}.pt"
            assert digest(f)==t["weights"]
            model[f.name]=t["weights"]
    assert len(model)==24 and not any((W/"inputs").iterdir())
    files={str(f.relative_to(W)):digest(f) for folder in ("src","protocol") for f in (W/folder).glob("*") if f.is_file()}
    persist("lock",dict(stage="FT6",parent=PARENT,sensor=PRIOR,seeds=SEEDS,methods=TAGS,starts=FIRST,configs=GENERATORS,
                        sizes=SIZES,low=2026124303,programs=files,weights=model,bootstrap=50000,rng=2026124350,limit=1.))
    print("FT6 LOCK",len(model),len(files),digest(R/"lock.json"),flush=True)


def check(full=True):
    q=read(R/"lock.json")
    assert q["stage"]=="FT6" and q["sensor"]==PRIOR==digest(F5/"records/lock.json") and q["parent"]==PARENT==digest(FW/"records/frozen.json")
    assert q["methods"]==list(TAGS) and q["limit"]==1.
    for k,h in q["programs"].items():
        assert digest(W/k)==h,k
    if full:
        for k,h in q["weights"].items():
            assert digest(S/"models"/k)==h
    return q


def save(offset,host):
    f=W/f"inputs/test_{offset:04d}.pt"
    C.store(f,host)
    return dict(name=f.name,sha=digest(f),size=f.stat().st_size)


@torch.no_grad()
def generate(job):
    check(False)
    strict()
    assert job in range(5)
    b=int(job==4)
    first=64*job-sum(SIZES[:b])
    config=schedule(GENERATORS[b],SIZES[b])
    if b==1:
        config["strain_rates"]=np.random.default_rng(2026124303).uniform(.018,.030,64).astype(np.float32)
    m=C.Mesh()
    solver=Reference(m)
    modes=np.zeros(4,dtype=int)
    times=[]
    files=[]
    start=C.now()
    with ThreadPoolExecutor(2) as pool:
        pending=[]
        for i in range(0,64,16):
            if len(pending)==2:
                files.append(pending.pop(0).result())
            sl=slice(first+i,first+i+16)
            params={k:v[sl] for k,v in config.items()}
            ids=np.arange(FIRST[b]+first+i,FIRST[b]+first+i+16)
            t0=C.now()
            raw=solver.simulate_batch(ids,hetero=SIGMAS[b],**params)
            t1=C.now()
            check_answer(m,raw,material(ids,params))
            assert torch.isfinite(raw["x"]).all() and torch.isfinite(raw["v"]).all()
            raw["mode"]=torch.as_tensor(params["load_modes"],device=m.device)
            modes+=np.bincount(params["load_modes"],minlength=4)
            # Store only the measured damage frames. The loader restores native frame indexing.
            raw["damage"]=raw["damage"][:,:129:4].contiguous()
            host={k:torch.empty_like(raw[k],device="cpu",pin_memory=True) for k in FIELDS}
            for k,v in host.items():
                v.copy_(raw[k],non_blocking=True)
            times.append(dict(n=16,compute_s=t1-t0,check_transfer_s=C.now()-t1))
            pending.append(pool.submit(save,job*64+i,host))
            del raw,host
        files.extend(t.result() for t in pending)
    return dict(group=b,start=FIRST[b]+first,config=GENERATORS[b],sigma=SIGMAS[b],modes=modes.tolist(),
                files=files,work_units=64,timings=times,elapsed_s=C.now()-start)


def panel():
    lock=check()
    q=success("new",5)
    assert lock["at"]<q["registered"]
    files={}
    seen=set()
    modes=np.zeros((2,4),dtype=int)
    for j in range(5):
        rec=read(R/f"new/newMotion_{j}.json")["result"]
        b=int(j==4)
        assert rec["start"]==FIRST[b]+j*64-sum(SIZES[:b]) and rec["sigma"]==SIGMAS[b]
        seen.update(range(rec["start"],rec["start"]+64))
        modes[b]+=rec["modes"]
        for v in rec["files"]:
            f=W/"inputs"/v["name"]
            assert f.name not in files and digest(f)==v["sha"] and f.stat().st_size==v["size"]
            files[f.name]=v["sha"]
    assert len(seen)==320 and len(files)==20
    assert modes.tolist()==[[64]*4,[16]*4]
    persist("panel",dict(n=320,files=files,lock=digest(R/"lock.json"),modes=modes.tolist()))
    print("MOTION",len(files),modes.tolist(),digest(R/"panel.json"),flush=True)


def cases(batch):
    panel=read(R/"panel.json")
    assert panel["lock"]==digest(R/"lock.json") and 0<=batch<5
    fs=[W/f"inputs/test_{i:04d}.pt" for i in range(64*batch,64*batch+64,16)]
    for f in fs:
        assert digest(f)==panel["files"][f.name]
    d=join(fs,FIELDS)
    assert d["damage"].shape==(64,33,C.E)
    buf=d["damage"].new_full((64,129,C.E),float("nan"))
    buf[:,::4]=d["damage"]
    d["damage"]=buf
    return d


if __name__=="__main__":
    assert __debug__
    import sys
    {"lock":freeze,"panel":panel,"check":check}[sys.argv[1]]()
