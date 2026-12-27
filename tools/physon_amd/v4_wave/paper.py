"""Paired 2-D cases for confidence and pixel observation. No test creation before model lock."""
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
import numpy as np
import core32 as C
from gate32 import W,S,R,digest,persist,success,read
from world4 import strict
from inputs7 import materials
from datax import schedule,check_answer,Reference
from cases7d import connection
from separate7 import original

F7D=Path(os.environ["F7D"])
F7R=Path(os.environ["F7R"])
PARENT="2dc8daa320852ca7d5afd497a249e95ab537986707c4b826079578b113080865"
RELEASE="3bd2c8adaa203c455ff329358be86c6ee1794de14d246110e6e8a214369e7edd"
SPLITS=("fit","dev","cal","main","low","stress")
SIZES=(512,64,64,256,64,128)
STARTS=(3100000,3110000,3120000,3200000,3210000,3220000)
TRAIN=(("dev",0),("cal",0))+tuple(("fit",i*64) for i in range(8))
TEST=tuple((g,i) for g,n in zip(SPLITS[3:],SIZES[3:]) for i in range(0,n,64))
SEEDS=tuple(range(101,109))


def parent(full=False):
    assert digest(F7D/"records/lock.json")==PARENT
    for f,h in read(F7D/"records/lock.json")["programs"].items():
        assert digest(F7D/f)==h
    assert digest(Path(os.environ["K7R"])/"physon-observer-ft7.zip")==RELEASE
    assert digest(W/"src/launch.py")=="6e9695ebf4238210d06785df9eca43043dd1472b261b0360bb661ad738ee57c1"
    assert digest(Path(os.environ["P0"])/"src/pd_reference_v4.py")==C.SOLVER_HASH
    if full:
        original(True)
        connection(True)
    return read(F7D/"records/lock.json")


def split(g):
    j=SPLITS.index(g)
    z=schedule(2026128101+j,SIZES[j])
    if g=="low":
        z["strain_rates"]=np.random.default_rng(2026128107).uniform(.018,.030,64).astype(np.float32)
    return j,z


def write(g,i,d):
    f=S/("work" if g in SPLITS[:3] else "data")/f"{g}_{i:04d}.pt"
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
        rng=np.random.default_rng([2026128111+SPLITS.index(g),start+i])
        seen[i]=rng.random((4,C.N))<visible
        noise[i]=rng.normal(0.,sigma,(4,C.N,2))
        probe[i]=rng.random((4,C.E))<.5
    return dict(x=x,v=v,first=d["first"].cpu(),mode=torch.tensor(params["load_modes"]),noise=torch.from_numpy(noise),
                seen=torch.from_numpy(seen),probe=torch.from_numpy(probe),
                **{k:d[k].cpu().clone() for k in ("A","axis","rate","ramp")})


@torch.no_grad()
def generate(arm,index):
    final=arm=="paper"
    strict()
    if final:
        from gatewave import sealed
        sealed()
    else:
        assert not (R/"lock.json").exists()
        parent(index==0)
    g,start=(TEST if final else TRAIN)[index]
    j,config=split(g)
    sigma=.35 if g=="stress" else .25
    m=C.Mesh()
    sim=Reference(m)
    counts=np.zeros(4,int)
    t0=C.now()
    if arm=="warmData":
        args={k:v[48:64] for k,v in config.items()}
        # Warm up on a disjoint non-test synthetic batch.
        tmp=sim.simulate_batch(np.arange(3090000,3090016),**args)
        del tmp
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
    return dict(group=g,offset=start,seed=STARTS[j]+start,schedule=2026128101+j,noise=2026128111+j,
                sigma=sigma,counts=counts.tolist(),files=files,timing=times,warm=ready-t0,seconds=duration,
                peak_mib=torch.cuda.max_memory_allocated()/2**20,rate=64/duration,batch=16,work_units=64)


def collect(train=True):
    plan=TRAIN if train else TEST
    if train:
        success("first",1)
        success("prepare",9)
        assert not (R/"lock.json").exists()
    else:
        assert read(R/"lock.json")["at"]<success("new",14)["registered"]
    counts={}
    files={}
    for j,(g,i) in enumerate(plan):
        name=("first/warmData" if j==0 else "prepare/baseData") if train else "new/paper"
        t=read(R/f"{name}_{j}.json")["result"]
        assert t["group"]==g and i==t["offset"] and t["seed"]==STARTS[SPLITS.index(g)]+i
        counts[g]=counts.get(g,np.zeros(4,int))+np.array(t["counts"])
        for meta in t["files"]:
            path=S/("work" if train else "data")/meta["name"]
            assert path.name not in files and digest(path)==meta["sha"] and path.stat().st_size==meta["size"]
            files[path.name]=meta
    for g,m in counts.items():
        assert m.tolist()==[SIZES[SPLITS.index(g)]//4]*4
    return dict(modes={g:x.tolist() for g,x in counts.items()},files=files)


def prepare():
    record=collect(True)
    persist("prepared",dict(**record,script=digest(Path(__file__)),parent=PARENT,baseline=RELEASE))
    print("SET",len(record["files"]),record["modes"],digest(R/"prepared.json"),flush=True)


def load(g,i=0,n=64):
    assert g in SPLITS and n%16==0 and i%16==0 and 0<=i<i+n<=SIZES[SPLITS.index(g)]
    train=g in SPLITS[:3]
    path="prepared" if train else "panel"
    index=read(R/(path+".json"))
    if not train:
        assert index["lock"]==digest(R/"lock.json")
    objs=[]
    for j in range(i,i+n,16):
        f=S/("work" if train else "data")/f"{g}_{j:04d}.pt"
        assert digest(f)==index["files"][f.name]["sha"]
        objs.append(C.pack(f))
    return {k:torch.cat([v[k] for v in objs]).cuda() for k in objs[0]}


if __name__=="__main__":
    prepare()
