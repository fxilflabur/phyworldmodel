"""No confirmation labels are generated before the cross-stage lock."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import numpy as np
import torch
from gate32 import R,S,W,read,digest,success,persist
import core32 as C
from datax import Reference,schedule,FIELDS,join
from inputs4 import pins,PR,SR,PARENT
from world4 import strict
from controls4 import pin,FW,WS,FT,FS,FCHECK
from matrix4 import (SEEDS,SUBSET,GENERATORS,FIRST,SIGMAS,SIZES,group,MAIN,COMPLETE,AUX,PARTITIONS)
from summarize4 import validate_record


def dependency():
    pins()
    primary=pin()
    two=read(FW/"records/frozen.json")
    assert two["champion"]=="STE" and two["parent"]==FCHECK
    for stage,storage,lock in ((FT,FS,primary),(FW,WS,two)):
        for file,h in lock["programs"].items():
            assert digest(stage/file)==h,file
        for file,h in lock["weights"].items():
            assert digest(storage/"models"/file)==h,file
        for file,h in lock["policies"].items():
            assert digest(stage/"records"/file)==h,file
    for file,h in read(PR/"records/seal.json")["weights"].items():
        assert digest(SR/"models"/file)==h,file
    return digest(FW/"records/frozen.json")


def controls():
    success("pilot",1)
    success("controls",16)
    success("controls-eval",16)
    assert read(R/"pilot/pilotMask_101.json")["result"]["status"]=="PASS"
    models={}
    config={}
    for key in ("now","self"):
        for seed in SUBSET:
            train=read(R/f"controls/{key}_{seed}.json")["result"]
            f=R/f"controls-eval/val{key}_{seed}.json"
            rec=read(f)["result"]
            validate_record(rec)
            name=f"{key}_{seed}.pt"
            assert train["fit"]["weights"]==rec["weights"]==digest(S/"models"/name)
            assert train["prior"]==read(FT/"records/frozen.json")["weights"][f"ablate_C{key}_{seed}.pt"]
            models[name]=rec["weights"]
            config[f.name]=digest(f)
    return models,config


def freeze():
    prior=dependency()
    models,config=controls()
    success("speed-r1",1)
    t=read(R/"speed-r1/speed_101.json")["result"]
    assert t["status"]=="PASS" and t["role"]=="dev"
    assert not list((S/"data").iterdir())
    scripts={str(f.relative_to(W)):digest(f) for group_name in ("src","protocol") for f in (W/group_name).glob("*") if f.is_file()}
    persist("lock",dict(role="FT3",seeds=SEEDS,mask_seeds=SUBSET,starts=FIRST,configs=GENERATORS,sizes=SIZES,
                        heterogeneity=SIGMAS,paths=COMPLETE,controls=AUX,primary=MAIN,partitions=PARTITIONS,
                        old=PARENT,ft1=FCHECK,ft2=prior,programs=scripts,weights=models,policies=config,
                        bootstrap=50000,rng=2026124040,speed=digest(R/"speed-r1/speed_101.json")))
    print("LOCK",len(models),len(config),len(scripts),digest(R/"lock.json"),flush=True)


def check(full=True):
    lock=read(R/"lock.json")
    assert lock["role"]=="FT3" and lock["old"]==PARENT and lock["ft1"]==FCHECK
    assert lock["ft2"]==digest(FW/"records/frozen.json")
    assert lock["speed"]==digest(R/"speed-r1/speed_101.json")
    for file,h in lock["programs"].items():
        assert digest(W/file)==h,file
    if full:
        assert lock["ft2"]==dependency()
        for file,h in lock["weights"].items():
            assert digest(S/"models"/file)==h
        for file,h in lock["policies"].items():
            assert digest(R/"controls-eval"/file)==h
    return lock


def verify_generation(m,d,ids,params,sigma):
    # Simulator-only material replay, discarded after checking the source. No model sees these fields.
    k=np.empty((len(ids),m.e),dtype=np.float32)
    crit=np.empty_like(k)
    for i,seed in enumerate(ids):
        rng=np.random.default_rng(int(seed))
        k[i]=float(params["stiffness_scales"][i])*(1.+sigma*rng.uniform(-1.,1.,m.e))
        crit[i]=.095*float(params["crit_scales"][i])*(1.+sigma*rng.uniform(-1.,1.,m.e))
    k=2.*torch.as_tensor(k,device=m.device)
    crit=torch.as_tensor(crit,device=m.device)
    assert 256*.075*.45*float(crit.max())<1.
    for t in (66,119,159,201,245):
        st=m.geometry(d["x"][:,t])[0]
        live=d["first"]>t
        assert torch.equal((k*st*live).half(),d["mag"][:,t])
        assert torch.equal((st>crit)&live,d["first"]==t+1)


def save(offset,host):
    f=S/f"data/test_{offset:04d}.pt"
    C.store(f,host)
    return dict(name=f.name,sha=digest(f),size=f.stat().st_size)


@torch.no_grad()
def generate(job):
    check(False)
    strict()
    b=group(job)
    first=64*job-sum(SIZES[:b])
    config=schedule(GENERATORS[b],SIZES[b])
    if b==1:
        config["strain_rates"]=np.random.default_rng(2026124004).uniform(.018,.030,64).astype(np.float32)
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
            verify_generation(m,raw,ids,params,SIGMAS[b])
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
    q=success("new",11)
    assert lock["at"]<q["registered"]
    files={}
    seen=set()
    modes=np.zeros((3,4),dtype=int)
    for j in range(11):
        rec=read(R/f"new/new_{j}.json")["result"]
        b=group(j)
        assert rec["start"]==FIRST[b]+j*64-sum(SIZES[:b]) and rec["sigma"]==SIGMAS[b]
        seen.update(range(rec["start"],rec["start"]+64))
        modes[b]+=rec["modes"]
        for v in rec["files"]:
            f=S/"data"/v["name"]
            assert f.name not in files and digest(f)==v["sha"] and f.stat().st_size==v["size"]
            files[f.name]=v["sha"]
    assert len(seen)==704 and len(files)==44
    assert modes.tolist()==[[128]*4,[16]*4,[32]*4]
    persist("panel",dict(n=704,files=files,lock=digest(R/"lock.json"),modes=modes.tolist()))
    print("CONFIRM",len(files),modes.tolist(),digest(R/"panel.json"),flush=True)


def cases(batch):
    panel=read(R/"panel.json")
    assert panel["lock"]==digest(R/"lock.json") and 0<=batch<11
    fs=[S/f"data/test_{i:04d}.pt" for i in range(64*batch,64*batch+64,16)]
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
