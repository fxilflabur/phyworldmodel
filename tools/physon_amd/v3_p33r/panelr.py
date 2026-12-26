"""Release a single panel only after all pre-assigned new training chains have finished."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import numpy as np
import sys
import torch
import core32 as C
from gate32 import R,S,W,read,digest,persist,success
from inputs_r import check_programs,FRESH
from datax import schedule,material,check_answer,Reference,FIELDS,join
from run32 import configure

STARTS=(1690000,1691000)
CONFIG=(2026123401,2026123402)


def receipt(s):
    assert s in FRESH
    return read(R/("baseline" if s==101 else "train")/f"chain_{s}.json")["result"]


def logged():
    all_weights={}
    for s in FRESH:
        q=receipt(s)
        assert q["seed"]==s and q["status"]=="PASS" and q["calibration"]["matched"]==[76,128]
        assert q["work_units"]==48*(26144+18240)+4096*36
        for name,k in (("AP","ap"),("D","temporal"),("heads","heads"),("settings",None)):
            suffix=".pt" if k else ".json"
            f=S/"models"/(name+"_"+str(s)+suffix)
            assert digest(f)==(q[k]["weights"] if k else q["settings_sha"])
            all_weights[f.name]=digest(f)
    return all_weights


def seal():
    check_programs()
    assert digest(Path(os.environ["P0"])/"src/pd_reference_v4.py")==C.SOLVER_HASH
    success("baseline",1)
    success("train",15)
    success("check",1)
    assert read(R/"check/checkR_101.json")["result"]["status"]=="PASS"
    assert not list((S/"data").iterdir())
    programs={str(f.relative_to(W)):digest(f) for k in ("src","protocol") for f in (W/k).glob("*") if f.is_file()}
    model_files=logged()
    persist("seal",dict(sources=digest(R/"sources.json"),weights=model_files,programs=programs,seeds=FRESH,n=256,low=64,
                        starts=STARTS,config=CONFIG,origins=[19,32],draws=50000,rng=2026123433,
                        primary=["risk256","hybrid"],alpha=.05,min_seeds=12))
    print("SEALED",len(model_files),len(programs),len(FRESH),flush=True)


def check():
    lock=read(R/"seal.json")
    assert lock["sources"]==digest(R/"sources.json")
    check_programs()
    for name,h in lock["programs"].items():
        assert digest(W/name)==h,name
    for name,h in lock["weights"].items():
        assert digest(S/"models"/name)==h,name
    return lock


def save_batch(offset,host):
    p=S/f"data/replica_{offset:04d}.pt"
    C.store(p,host)
    return dict(file=p.name,sha=digest(p),size=p.stat().st_size)


@torch.no_grad()
def generate(job):
    assert 0<=job<5
    check()
    configure()
    m=C.Mesh()
    ref=Reference(m)
    low=int(job==4)
    offset=0 if low else job*64
    params=schedule(CONFIG[low],64 if low else 256)
    if low:
        params["strain_rates"]=np.random.default_rng(2026123403).uniform(.018,.030,64).astype(np.float32)
    wall=[]
    files=[]
    modes=np.zeros(4,dtype=int)
    t0=C.now()
    with ThreadPoolExecutor(2) as pool:
        tasks=[]
        for i in range(0,64,16):
            if len(tasks)==2:
                files.append(tasks.pop(0).result())
            begin=C.now()
            args={k:v[offset+i:offset+i+16] for k,v in params.items()}
            ids=np.arange(STARTS[low]+offset+i,STARTS[low]+offset+i+16)
            raw=ref.simulate_batch(ids,**args)
            generated=C.now()
            check_answer(m,raw,material(ids,args))
            raw["mode"]=torch.as_tensor(args["load_modes"],device=m.device)
            raw["damage"]=raw["damage"][:,:129].contiguous()
            assert torch.isfinite(raw["x"]).all() and torch.isfinite(raw["v"]).all()
            host={k:torch.empty_like(raw[k],device="cpu",pin_memory=True) for k in FIELDS}
            for k,v in host.items():
                v.copy_(raw[k],non_blocking=True)
            modes+=np.bincount(args["load_modes"],minlength=4)
            tasks.append(pool.submit(save_batch,64*job+i,host))
            wall.append([generated-begin,C.now()-generated])
            del raw,host
        files.extend(t.result() for t in tasks)
    return dict(work_units=64,files=files,modes=modes.tolist(),first=STARTS[low]+offset,low=bool(low),
                clock=wall,seconds=C.now()-t0,batch=16)


def panel():
    lock=check()
    queue=success("new",5)
    assert lock["at"]<queue["registered"]
    files={}
    modes=np.zeros((2,4),dtype=int)
    for j in range(5):
        q=read(R/f"new/generateR_{j}.json")["result"]
        b=int(j==4)
        assert q["first"]==STARTS[b]+(j*64 if not b else 0)
        modes[b]+=q["modes"]
        for entry in q["files"]:
            k=entry["file"]
            f=S/"data"/k
            assert k not in files and digest(f)==entry["sha"] and f.stat().st_size==entry["size"]
            files[k]=entry["sha"]
    assert len(files)==20 and modes.tolist()==[[64]*4,[16]*4]
    persist("replica",dict(parent=digest(R/"seal.json"),modes=modes.tolist(),files=files,n=320))
    print("PANEL",modes.tolist(),flush=True)


def load_cases(batch):
    assert batch in range(5)
    q=read(R/"replica.json")
    assert q["parent"]==digest(R/"seal.json")
    files=[S/f"data/replica_{i:04d}.pt" for i in range(64*batch,64*batch+64,16)]
    for f in files:
        assert digest(f)==q["files"][f.name]
    return join(files,FIELDS)


if __name__=="__main__":
    assert __debug__
    {"seal":seal,"panel":panel,"check":check}[sys.argv[1]]()
