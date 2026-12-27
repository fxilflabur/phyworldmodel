"""Final independent combination. No fitting, selection or test readback into earlier stages."""
from pathlib import Path
import os
import sys
import torch
import numpy as np
import core32 as C
from world4 import strict
from inputs7 import FRAMES,SEEDS,materials,store
from datax import check_answer,schedule,Reference
from gate32 import W,S,R,digest,read,persist,success
from separate7 import PRIOR,original
from contrast7d import LABELS,NAMES,SIZES,SPLITS

F7C,K7C,F7B=map(Path,(os.environ["F7C"],os.environ["K7C"],os.environ["F7B"]))
C_LOCK="1be7f69c633d21e1829d4f613ce329c316241c26747ce3cd7f56298e5d7c4b93"
B_LOCK="f7afe9687334784ca49f6997a13116ab092dedec6dd1d4472e4d967b3e3d5f6d"
GEN=(2026127401,2026127402,2026127403)
FIRST=(2800000,2810000,2820000)
NOISE=(2026127411,2026127412,2026127413)
SIGMA=(.25,.25,.35)
ORDER=tuple((g,i) for g,n in zip(NAMES,SIZES) for i in range(0,n,64))


def connection(full=False):
    q=original(full)
    assert digest(F7B/"records/lock.json")==B_LOCK and digest(F7C/"records/lock.json")==C_LOCK
    lock=read(F7C/"records/lock.json")
    assert lock["parent"]==PRIOR and lock["policy"]==q["policies"]["FT2"]
    assert digest(F7B/"src/separate7.py")==lock["dependency"]
    for k,h in lock["programs"].items():
        assert digest(F7C/k)==h
    if full:
        for k,h in lock["weights"].items():
            assert digest(K7C/"models"/k)==h
    return lock


def seal():
    z=connection(True)
    success("pilot",1)
    assert read(R/"pilot/dryD_101.json")["result"]["status"]=="PASS"
    assert not any((S/"data").iterdir()) and not any((S/"stats").iterdir())
    scripts={str(f.relative_to(W)):digest(f) for path in ("src","protocol") for f in (W/path).glob("*") if f.is_file()}
    persist("lock",dict(stage="FT7D",parent=PRIOR,bridge=B_LOCK,combined=C_LOCK,programs=scripts,
                        pilot=digest(R/"pilot/dryD_101.json"),seeds=SEEDS,weights=z["weights"],policy=z["policy"],
                        times=FRAMES,starts=FIRST,configs=GEN,sensor=NOISE,low=2026127404,
                        paths=LABELS,bootstrap=50000,rng=2026127450))
    print("FT7D SEALED",digest(R/"lock.json"),flush=True)


def check():
    q=read(R/"lock.json")
    assert q["combined"]==C_LOCK and q["weights"]==connection()["weights"] and q["paths"]==list(LABELS)
    for k,h in q["programs"].items():
        assert digest(W/k)==h
    return q


@torch.no_grad()
def generate(j):
    strict()
    check()
    g,start=ORDER[j]
    i=NAMES.index(g)
    cfg=schedule(GEN[i],SIZES[i])
    if g=="low":
        cfg["strain_rates"]=np.random.default_rng(2026127404).uniform(.018,.030,64).astype(np.float32)
    m=C.Mesh()
    solver=Reference(m)
    files=[]
    timing=[]
    for t in range(start,start+64,16):
        ids=np.arange(FIRST[i]+t,FIRST[i]+t+16)
        params={k:v[t:t+16] for k,v in cfg.items()}
        tick=C.now()
        d=solver.simulate_batch(ids,hetero=SIGMA[i],**params)
        done=C.now()
        mat=materials(ids,params,SIGMA[i])
        check_answer(m,d,dict(k=mat[:,:,0],crit=mat[:,:,1]))
        x=d["x"][:,::4].contiguous().cpu()
        v=d["v"][:,::4].contiguous().cpu()
        assert x.isfinite().all() and v.isfinite().all()
        noise=np.empty((16,4,C.N,2),np.float32)
        seen=np.empty((16,4,C.N),bool)
        probe=np.empty((16,4,C.E),bool)
        for a in range(16):
            rng=np.random.default_rng([NOISE[i],t+a])
            seen[a]=rng.random((4,C.N))<(.4 if i==2 else .6)
            noise[a]=rng.normal(0.,.0016 if i==2 else .0008,(4,C.N,2))
            probe[a]=rng.random((4,C.E))<.5
        payload=dict(x=x,v=v,target=mat,mode=torch.as_tensor(params["load_modes"]).long(),
                     seen=torch.from_numpy(seen),noise=torch.from_numpy(noise),probe=torch.from_numpy(probe),
                     **{k:d[k].cpu().clone() for k in ("first","axis","rate","A","ramp")})
        copied=C.now()
        files.append(store(g,t,payload))
        timing.append(dict(solve_s=done-tick,copy_s=copied-done,write_s=C.now()-copied))
        del payload,d
    return dict(group=g,start=FIRST[i]+start,sigma=SIGMA[i],sensor=NOISE[i],config=GEN[i],files=files,timing=timing,
                modes=np.bincount(cfg["load_modes"][start:start+64],minlength=4).tolist(),work_units=64)


def panel():
    q=check()
    assert q["at"]<success("new",11)["registered"]
    files={}
    counts=np.zeros((3,4),int)
    for j,(group,start) in enumerate(ORDER):
        d=read(R/f"new/newD_{j}.json")["result"]
        i=NAMES.index(group)
        assert d["start"]==FIRST[i]+start and d["group"]==group and d["sensor"]==NOISE[i] and d["sigma"]==SIGMA[i]
        counts[i]+=d["modes"]
        for item in d["files"]:
            p=S/"data"/item["name"]
            assert p.name not in files and digest(p)==item["sha"] and item["size"]==p.stat().st_size
            files[p.name]=item
    assert len(files)==44 and counts.tolist()==[[128]*4,[16]*4,[32]*4]
    persist("panel",dict(lock=digest(R/"lock.json"),files=files,modes=counts.tolist(),n=704))
    print("FT7D PANEL",digest(R/"panel.json"),flush=True)


def dataset(group,start):
    q=read(R/"panel.json")
    assert q["lock"]==digest(R/"lock.json") and (group,start) in ORDER
    shards=[]
    for i in range(start,start+64,16):
        f=S/f"data/{group}_{i:04d}.pt"
        assert q["files"][f.name]["sha"]==digest(f)
        shards.append(C.pack(f))
    return {k:torch.cat([z[k] for z in shards]).cuda() for k in shards[0]}


if __name__=="__main__":
    assert __debug__
    {"seal":seal,"panel":panel,"check":check}[sys.argv[1]]()
