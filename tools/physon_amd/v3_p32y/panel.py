"""Frozen before generation. Private material scores live in separate files."""
from pathlib import Path
import os
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from gate32 import R,S,W,digest,read,success,persist
import core32 as C
from datax import parent,schedule,material,check_answer,Reference,FIELDS,join
from run32 import configure

PX=Path(os.environ.get("PX","/nonexistent"))
XPLAN="605e836be3eceadf547068016faade418c9d70ab92bf4f47d015bef0e314d26e"
CONFIG=(2026122901,2026122902)
STARTS=(1390000,1391000)


def xpolicy(a,seed):
    p=PX/"records/xplan.json"
    assert digest(p)==XPLAN
    f=PX/f"records/decisions/calibrate{a}_{seed}.json"
    assert digest(f)==read(p)["policies"][f.name]
    return read(f)["result"]


def dependencies():
    parent()
    assert digest(PX/"records/xplan.json")==XPLAN
    files=read(PX/"records/xplan.json")["programs"]
    for name,h in files.items():
        assert digest(PX/name)==h
    for a in "RDT":
        for s in range(42,47):
            xpolicy(a,s)
    assert digest(Path(os.environ["P0"])/"src/pd_reference_v4.py")==C.SOLVER_HASH


def seal():
    dependencies()
    success("pilot",1)
    success("twin-base",1)
    success("twin-rest",3)
    baseline=read(R/"pilot/pilot_42.json")["result"]
    assert baseline["status"]=="PASS" and baseline["n"]==64 and baseline["chunk"] in (1,4)
    assert not list((S/"data").iterdir()) and not list((S/"oracle").iterdir())
    scripts={str(f.relative_to(W)):digest(f) for k in ("src","protocol") for f in (W/k).glob("*") if f.is_file()}
    persist("frozen",dict(role="confirmation",xplan=XPLAN,programs=scripts,chunk=baseline["chunk"],
                          starts=STARTS,config=CONFIG,n=256,low=64,origins=[19,32],bootstrap=10000,rng=2026122932))
    print("LOCK",len(scripts),baseline["chunk"],flush=True)


def check():
    lock=read(R/"frozen.json")
    for name,h in lock["programs"].items():
        assert digest(W/name)==h,name
    dependencies()
    return lock


def write_part(offset,outputs,answers):
    def write(path,x):
        C.store(path,x)
        return dict(name=path.name,size=path.stat().st_size,sha=digest(path))
    return [write(S/f"data/case_{offset:04d}.pt",outputs),write(S/f"oracle/target_{offset:04d}.pt",answers)]


@torch.no_grad()
def generate(job):
    assert 0<=job<5
    check()
    configure()
    mesh=C.Mesh()
    sim=Reference(mesh)
    low=int(job==4)
    offset=0 if low else job*64
    params=schedule(CONFIG[low],64 if low else 256)
    if low:
        params["strain_rates"]=np.random.default_rng(2026122903).uniform(.018,.030,64).astype(np.float32)
    elapsed=[]
    files=[]
    modes=np.zeros(4,dtype=int)
    t0=C.now()
    with ThreadPoolExecutor(2) as pool:
        pool_jobs=[]
        for i in range(0,64,16):
            if len(pool_jobs)>=2:
                files.extend(pool_jobs.pop(0).result())
            start=C.now()
            args={k:v[offset+i:offset+i+16] for k,v in params.items()}
            ids=np.arange(STARTS[low]+offset+i,STARTS[low]+offset+i+16)
            y=sim.simulate_batch(ids,**args)
            ref=C.now()
            y["mode"]=torch.as_tensor(args["load_modes"],device=mesh.device)
            truth=material(ids,args)
            check_answer(mesh,y,truth)
            y["damage"]=y["damage"][:,:129].contiguous()
            assert torch.isfinite(y["x"]).all() and torch.isfinite(y["v"]).all()
            host={k:torch.empty_like(y[k],device="cpu",pin_memory=True) for k in FIELDS}
            for key,v in host.items():
                v.copy_(y[key],non_blocking=True)
            modes+=np.bincount(args["load_modes"],minlength=4)
            pool_jobs.append(pool.submit(write_part,64*job+i,host,dict(crit=truth["crit"])))
            elapsed.append([ref-start,C.now()-ref])
            del y,host
        for q in pool_jobs:
            files.extend(q.result())
    return dict(work_units=64,files=files,modes=modes.tolist(),first=STARTS[low]+offset,low=bool(low),
                clock=elapsed,seconds=C.now()-t0,batch=16)


def panel():
    lock=check()
    queue=success("new",5)
    assert lock["at"]<queue["registered"]
    files={}
    modes=np.zeros((2,4),dtype=int)
    for j in range(5):
        v=read(R/f"new/simulate_{j}.json")["result"]
        b=int(j==4)
        assert v["first"]==STARTS[b]+(j*64 if not b else 0)
        modes[b]+=v["modes"]
        for item in v["files"]:
            k=item["name"]
            p=S/("data" if k.startswith("case_") else "oracle")/k
            assert k not in files and p.stat().st_size==item["size"] and digest(p)==item["sha"]
            files[k]=item["sha"]
    assert len(files)==40 and modes.tolist()==[[64]*4,[16]*4]
    persist("confirm",dict(parent=digest(R/"frozen.json"),modes=modes.tolist(),files=files,n=320))
    print("PANEL",modes.tolist(),flush=True)


def load(batch,scoring_only=False):
    assert batch in range(5)
    fs=read(R/"confirm.json")
    assert fs["parent"]==digest(R/"frozen.json")
    files=[]
    for i in range(64*batch,64*batch+64,16):
        p=S/(f"oracle/target_{i:04d}.pt" if scoring_only else f"data/case_{i:04d}.pt")
        assert digest(p)==fs["files"][p.name]
        files.append(p)
    return join(files,("crit",) if scoring_only else FIELDS)


if __name__=="__main__":
    assert __debug__
    {"seal":seal,"panel":panel,"check":check}[sys.argv[1]]()
