"""Disjoint prospective support and camera replication."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
import sys
import numpy as np
from gate32 import W,S,R,read,digest,persist,success
from world4 import strict
import core32 as C
from datax import schedule,check_answer,Reference
from inputs7 import materials
from choose8r import WX,SW,PARENT,check_parent,GRID
from paper import SEEDS
SPLITS=("main","low","stress")
SIZES=(256,64,128)
STARTS=(3300000,3310000,3320000)
TEST=tuple((g,i) for g,n in zip(SPLITS,SIZES) for i in range(0,n,64))
PATHS=tuple(c+"_"+k for c in ("X","XB") for k in ("HR","ENERGY","SHARP","LATCH"))
MEDIA=("V","VD","JV","JVD","VDR")


def seal():
    for k,n in (("pilot",1),("tune",9),("check",2)):
        success(k,n)
    assert not any((S/"data").iterdir()) and not any((S/"stats").iterdir())
    parent=check_parent(True)
    a=read(R/"selected.json")
    assert a["choice"]==min(a["criteria"])[2] and a["settings"]==list(GRID[a["choice"]])
    for s in (101,102):
        assert read(R/f"check/testR_{s}.json")["result"]["status"]=="PASS"
    code={str(f.relative_to(W)):digest(f) for path in ("src","protocol") for f in (W/path).glob("*") if f.is_file()}
    persist("lock",dict(parent=PARENT,weights=parent["weights"],programs=code,policy=a["settings"],starts=STARTS,
                        sensors=[2026128211,2026128212,2026128213],source=[2026128201,2026128202,2026128203],
                        seeds=SEEDS,paths=PATHS,media=MEDIA,quality=65,rng=2026128250,reps=50000,selected=digest(R/"selected.json")))
    print("REVISION",digest(R/"lock.json"),flush=True)


def sealed():
    q=read(R/"lock.json")
    assert check_parent()["weights"]==q["weights"] and q["parent"]==PARENT
    assert digest(R/"selected.json")==q["selected"]
    for k,h in q["programs"].items():
        assert digest(W/k)==h
    return q


def split(g):
    j=SPLITS.index(g)
    z=schedule(2026128201+j,SIZES[j])
    if g=="low":
        z["strain_rates"]=np.random.default_rng(2026128204).uniform(.018,.030,64).astype(np.float32)
    return j,z


def write(g,i,d):
    f=S/"data"/f"{g}_{i:04d}.pt"
    C.store(f,d)
    return dict(name=f.name,sha=digest(f),size=f.stat().st_size)


def condense(d,params,g,start):
    n=len(d["x"])
    sigma,visible=(.0016,.40) if g=="stress" else (.0008,.60)
    x=d["x"][:,::4].contiguous().cpu()
    v=d["v"][:,::4].contiguous().cpu()
    assert torch.isfinite(x).all() and torch.isfinite(v).all() and x.shape==(n,65,C.N,2)
    noise=np.empty((n,4,C.N,2),np.float32)
    seen=np.empty((n,4,C.N),bool)
    probe=np.empty((n,4,C.E),bool)
    for i in range(n):
        rng=np.random.default_rng([2026128211+SPLITS.index(g),start+i])
        seen[i]=rng.random((4,C.N))<visible
        noise[i]=rng.normal(0.,sigma,(4,C.N,2))
        probe[i]=rng.random((4,C.E))<.5
    return dict(x=x,v=v,first=d["first"].cpu(),mode=torch.tensor(params["load_modes"]),noise=torch.from_numpy(noise),
                seen=torch.from_numpy(seen),probe=torch.from_numpy(probe),
                **{k:d[k].cpu().clone() for k in ("A","axis","rate","ramp")})


@torch.no_grad()
def generate(index):
    strict()
    sealed()
    g,start=TEST[index]
    j,config=split(g)
    sigma=.35 if g=="stress" else .25
    m=C.Mesh()
    sim=Reference(m)
    counts=np.zeros(4,int)
    t0=C.now()
    ready=C.now()
    torch.cuda.reset_peak_memory_stats()
    times=[]
    files=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        writes=[]
        for i in range(start,start+64,16):
            if len(writes)==2:
                files.append(writes.pop(0).result())
            params={k:v[i:i+16] for k,v in config.items()}
            ids=STARTS[j]+np.arange(i,i+16)
            t=C.now()
            d=sim.simulate_batch(ids,hetero=sigma,**params)
            step=C.now()
            mat=materials(ids,params,sigma)
            check_answer(m,d,dict(k=mat[...,0],crit=mat[...,1]))
            assert torch.equal(torch.einsum("nj,bkj->bnk",m.ref,d["A"]),d["axis"])
            pack=condense(d,params,g,i)
            mid=C.now()
            writes.append(pool.submit(write,g,i,pack))
            counts+=np.bincount(params["load_modes"],minlength=4)
            times.append(dict(physical=step-t,validate_and_transfer=mid-step))
            del d,pack
        files.extend(u.result() for u in writes)
    duration=C.now()-ready
    print("GENERATED",g,start,duration,flush=True)
    return dict(group=g,offset=start,seed=STARTS[j]+start,schedule=2026128201+j,noise=2026128211+j,
                sigma=sigma,counts=counts.tolist(),files=files,timing=times,warm=ready-t0,seconds=duration,
                peak_mib=torch.cuda.max_memory_allocated()/2**20,rate=64/duration,batch=16,work_units=64)


def panel():
    lock=sealed()
    assert lock["at"]<success("new",7)["registered"]
    counts={}
    files={}
    for j,(group,start) in enumerate(TEST):
        q=read(R/f"new/createR_{j}.json")["result"]
        assert q["group"]==group and q["seed"]==STARTS[SPLITS.index(group)]+start
        counts[group]=counts.get(group,np.zeros(4,int))+q["counts"]
        for f in q["files"]:
            path=S/"data"/f["name"]
            assert path.name not in files and path.stat().st_size==f["size"] and digest(path)==f["sha"]
            files[path.name]=f
    assert all(counts[g].tolist()==[n//4]*4 for g,n in zip(SPLITS,SIZES))
    assert len(files)==28
    persist("panel",dict(lock=digest(R/"lock.json"),modes={k:v.tolist() for k,v in counts.items()},files=files,unique=448))
    print("SEALED REVISION",digest(R/"panel.json"),flush=True)


if __name__=="__main__":
    {"lock":seal,"panel":panel,"check":sealed}[sys.argv[1]]()
