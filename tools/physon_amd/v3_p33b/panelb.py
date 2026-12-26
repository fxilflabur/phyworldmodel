"""Lock head, selection models, calibration and deployment paths before any new outcomes."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import os
import sys
from gate32 import R,S,W,digest,read,success,persist
import core32 as C
from run32 import configure
from sourcesb import inherited,SEAL,SZ
from datax import parent,schedule,material,check_answer,Reference,FIELDS,join
from dynamicsb import PATHS,QUOTAS

CONFIG=(2026123201,2026123202)
STARTS=(1590000,1591000)


def inherited_weights():
    values=inherited()
    parent()
    assert C.digest(Path(os.environ["P0"])/"src/pd_reference_v4.py")==C.SOLVER_HASH
    for k,h in values["weights"].items():
        if k.startswith(("D_","F_")):
            assert C.digest(SZ/"models"/k)==h


def seal():
    inherited_weights()
    success("base",1)
    success("design",10)
    success("verify",1)
    assert read(R/"base/baseB_42.json")["result"]["fork_end_equal"]
    assert read(R/"verify/verifyB_42.json")["result"]["status"]=="PASS"
    assert not list((S/"data").iterdir())
    weights={}
    policies={}
    for seed in range(42,47):
        q=read(R/f"design/learn_{seed}.json")["result"]
        model=S/f"models/u_{seed}.pt"
        assert digest(model)==q["weights"] and q["train_n"]==563200 and q["dev_n"]==70400
        weights[model.name]=q["weights"]
        c=R/f"design/caps_{seed}.json"
        assert read(c)["result"]["source"]=="cal"
        policies[c.name]=digest(c)
    programs={str(f.relative_to(W)):digest(f) for k in ("src","protocol") for f in (W/k).glob("*") if f.is_file()}
    persist("seal",dict(parent=SEAL,weights=weights,policies=policies,programs=programs,
                        n=512,low=64,starts=STARTS,config=CONFIG,seeds=list(range(42,47)),bootstrap=10000,
                        rng=2026123334,paths=PATHS,budgets=QUOTAS,primary=[["risk256","A0"],["gain256","risk256"]]))
    print("SEALED",len(programs),len(weights),len(policies),flush=True)


def check():
    inherited_weights()
    q=read(R/"seal.json")
    assert q["parent"]==SEAL
    for name,h in q["programs"].items():
        assert digest(W/name)==h
    for name,h in q["weights"].items():
        assert digest(S/"models"/name)==h
    for name,h in q["policies"].items():
        assert digest(R/"design"/name)==h
    return q


def save_batch(offset,host):
    p=S/f"data/case_{offset:04d}.pt"
    C.store(p,host)
    return dict(file=p.name,sha=digest(p),size=p.stat().st_size)


@torch.no_grad()
def generate(job):
    assert 0<=job<9
    check()
    configure()
    m=C.Mesh()
    ref=Reference(m)
    low=int(job==8)
    offset=0 if low else job*64
    params=schedule(CONFIG[low],64 if low else 512)
    if low:
        params["strain_rates"]=np.random.default_rng(2026123203).uniform(.018,.030,64).astype(np.float32)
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
            raw["damage"]=raw["damage"][:,:77].contiguous()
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
    queue=success("new",9)
    assert lock["at"]<queue["registered"]
    files={}
    modes=np.zeros((2,4),dtype=int)
    for j in range(9):
        q=read(R/f"new/newB_{j}.json")["result"]
        b=int(j==8)
        assert q["first"]==STARTS[b]+(j*64 if not b else 0)
        modes[b]+=q["modes"]
        for entry in q["files"]:
            k=entry["file"]
            f=S/"data"/k
            assert k not in files and digest(f)==entry["sha"] and f.stat().st_size==entry["size"]
            files[k]=entry["sha"]
    assert len(files)==36 and modes.tolist()==[[128]*4,[16]*4]
    persist("holdout",dict(parent=digest(R/"seal.json"),modes=modes.tolist(),files=files,n=576))
    print("PANEL",modes.tolist(),flush=True)


def load_cases(batch):
    assert batch in range(9)
    q=read(R/"holdout.json")
    assert q["parent"]==digest(R/"seal.json")
    files=[S/f"data/case_{i:04d}.pt" for i in range(64*batch,64*batch+64,16)]
    for f in files:
        assert digest(f)==q["files"][f.name]
    return join(files,FIELDS)


if __name__=="__main__":
    assert __debug__
    {"seal":seal,"panel":panel,"check":check}[sys.argv[1]]()
