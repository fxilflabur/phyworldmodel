"""Independent spatial validation allocates only target-free model inputs."""
from pathlib import Path
import os
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from gate32 import R,S,W,digest,read,success,persist
import core32 as C
from datax import parent,schedule,material,check_answer,Reference,FIELDS,join,S32,PARENT_SHA
from run32 import configure

STARTS=(1490000,1491000)
CONFIG=(2026123101,2026123102)
PX=Path(os.environ.get("PX","/nonexistent"))


def dependencies():
    lock=parent()
    assert digest(PX/"records/xplan.json")=="605e836be3eceadf547068016faade418c9d70ab92bf4f47d015bef0e314d26e"
    for k,h in read(PX/"records/xplan.json")["programs"].items():
        assert digest(PX/k)==h
    assert digest(Path(os.environ["P0"])/"src/pd_reference_v4.py")==C.SOLVER_HASH
    idx=read(R/"inputs.json")["files"]
    assert len(idx)==72 and all(lock["train_data"][k]==h for k,h in idx.items())


def trained():
    q=success("fit",15)
    models={}
    for j in q["jobs"]:
        rec=read(R/"fit"/(j["name"]+".json"))["result"]
        f=S/f'models/{rec["code"]}_{rec["seed"]}.pt'
        assert digest(f)==rec["weights"]
        assert all(v["windows"]==4096*v["epochs"] for v in rec["stages"])
        models[f.name]=rec["weights"]
    assert len(models)==15
    return models


def seal():
    dependencies()
    success("bench-r1",1)
    success("integrity",1)
    assert read(R/"integrity/verifyZ_42.json")["result"]["status"]=="PASS"
    assert not list((S/"data").iterdir())
    scripts={str(f.relative_to(W)):digest(f) for k in ("src","protocol") for f in (W/k).glob("*") if f.is_file()}
    persist("seal",dict(role="spatial",parent=PARENT_SHA,programs=scripts,weights=trained(),
                        config=CONFIG,starts=STARTS,n=256,low=64,origin=19,seeds=list(range(42,47)),
                        bootstrap=10000,rng=2026123133,primary=[["A2","A1"],["A4","A3"]],family_alpha=.05))
    print("LOCK",len(scripts),flush=True)


def check():
    q=read(R/"seal.json")
    dependencies()
    for key,h in q["programs"].items():
        assert digest(W/key)==h,key
    for k,h in q["weights"].items():
        assert digest(S/"models"/k)==h
    return q


def save_batch(offset,host):
    p=S/f"data/spatial_{offset:04d}.pt"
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
        params["strain_rates"]=np.random.default_rng(2026123103).uniform(.018,.030,64).astype(np.float32)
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
    queue=success("new",5)
    assert lock["at"]<queue["registered"]
    files={}
    modes=np.zeros((2,4),dtype=int)
    for j in range(5):
        q=read(R/f"new/source_{j}.json")["result"]
        b=int(j==4)
        assert q["first"]==STARTS[b]+(j*64 if not b else 0)
        modes[b]+=q["modes"]
        for entry in q["files"]:
            k=entry["file"]
            f=S/"data"/k
            assert k not in files and digest(f)==entry["sha"] and f.stat().st_size==entry["size"]
            files[k]=entry["sha"]
    assert len(files)==20 and modes.tolist()==[[64]*4,[16]*4]
    persist("spatial",dict(parent=digest(R/"seal.json"),modes=modes.tolist(),files=files,n=320))
    print("PANEL",modes.tolist(),flush=True)


def load_cases(batch):
    assert batch in range(5)
    q=read(R/"spatial.json")
    assert q["parent"]==digest(R/"seal.json")
    files=[S/f"data/spatial_{i:04d}.pt" for i in range(64*batch,64*batch+64,16)]
    for f in files:
        assert digest(f)==q["files"][f.name]
    return join(files,FIELDS)


if __name__=="__main__":
    assert __debug__
    {"seal":seal,"panel":panel,"check":check}[sys.argv[1]]()
