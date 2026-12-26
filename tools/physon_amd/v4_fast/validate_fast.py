"""Post-freeze performance sample, independent of all FT3 confirmation sources."""
import itertools
from pathlib import Path
import torch
import json
import numpy as np
from gate32 import R,W,S,digest,persist,read,success
import core32 as C
from controls4 import FW,WS
from datax import Reference,schedule
from paired4 import load_net
from world4 import strict,forecast
from physics4 import prepare_mesh,inputs
from load4 import timed
from legacy4 import restore_old,predict_old
from fast_impl import create
from full_run import same
from compare_fast import settings

FV=Path(__import__("os").environ["FV"])
FROZEN="a471e573786758f9f1499c539a4d43293acb9c7c2ff24297b3ed059c1b3b4ed8"
CONFIG=2026124101
START=2200000
ORDERS=list(itertools.permutations(("old","standard","fast")))


def lock():
    for k in ("profile","ops","traj"):
        success(k,1)
    q=read(R/"traj/probeRoll_101.json")["result"]
    assert q["approved"] and q["faster"]
    assert digest(FW/"records/frozen.json")==FROZEN
    assert not (W/"prefixes").exists()
    codes={str(f.relative_to(W)):digest(f) for k in ("src","protocol") for f in (W/k).glob("*") if f.is_file()}
    persist("fast",dict(config=q["selected"],parent=FROZEN,seeds=list(range(101,117)),arms=ORDERS,
            start=START,generator=CONFIG,n=128,scripts=codes,dev=digest(R/"traj/probeRoll_101.json")))
    print("LOCKED",q["selected"],flush=True)


def check():
    q=read(R/"fast.json")
    assert digest(FW/"records/frozen.json")==q["parent"]==FROZEN
    for k,h in q["scripts"].items():
        assert digest(W/k)==h,k
    assert q["dev"]==digest(R/"traj/probeRoll_101.json")
    return q


@torch.no_grad()
def make():
    check()
    strict()
    m=C.Mesh()
    sim=Reference(m)
    cfg=schedule(CONFIG,128)
    assert np.bincount(cfg["load_modes"]).tolist()==[32]*4
    path=W/"prefixes"
    path.mkdir()
    files={}
    t0=C.now()
    for i in range(0,128,16):
        ids=np.arange(START+i,START+i+16)
        d=sim.simulate_batch(ids,**{k:v[i:i+16] for k,v in cfg.items()})
        # Discard all reference states after the last possible origin and all nonpublic fields.
        payload={k:d[k].cpu() for k in ("rate","ramp","A","axis")}
        payload["x"]=d["x"][:,:129:4].contiguous().cpu()
        payload["damage"]=d["damage"][:,:129:4].contiguous().cpu()
        payload["first"]=torch.where(d["first"]>128,257,d["first"]).cpu()
        assert torch.isfinite(payload["x"]).all()
        f=path/f"p_{i}.pt"
        C.store(f,payload)
        files[f.name]=digest(f)
        del d
    return dict(work_units=128,files=files,seconds=C.now()-t0,config=CONFIG,first=START,counts=[32]*4)


def get_input(batch):
    r=read(R/"samples/independent_0.json")["result"]
    pieces=[]
    for i in range(batch*64,batch*64+64,16):
        f=W/"prefixes"/f"p_{i}.pt"
        assert digest(f)==r["files"][f.name]
        pieces.append(C.load_part(f))
    d={k:torch.cat([v[k] for v in pieces],0) for k in pieces[0]}
    drives={k:d[k] for k in ("rate","ramp","A","axis")}
    return {i:(dict(x=d["x"][:,:i//4+1].contiguous(),damage=d["damage"][:,:i//4+1].contiguous(),
                    first=torch.where(d["first"]<=i,d["first"],257)),drives) for i in (76,128)}


def freeze_cpu(y):
    # Transfer for verification outside the synchronized prediction timers. No other
    # trajectory remains live on the GPU while measuring the next method.
    return {k:y[k].cpu() for k in ("x","v","first","cum","residual","violations")}


@torch.no_grad()
def independent(seed):
    if seed==0:
        return make()
    q=check()
    assert seed in q["seeds"]
    assert success("samples",1)["registered"]>q["at"]
    strict()
    start=C.now()
    m=prepare_mesh(C.Mesh())
    net=load_net(seed)
    acc=create(net,q["config"])
    old=restore_old(m,seed)
    assert all(torch.equal(a,b) for a,b in zip(net.parameters(),acc.parameters()))
    reported=[]
    warmed=0.
    for batch in (0,1):
        full=get_input(batch)
        for size in ((64,1) if not batch else (64,)):
            for at in (76,128):
                v=full[at]
                if size==1:
                    # Each seed uses a different case for single-scene measurement.
                    v=tuple({k:y[seed-101:seed-100] for k,y in z.items()} for z in v)
                old_label="risk19" if at==76 else "hybrid32"
                limit=settings(seed,at)["limit"]
                def run(name,stop=256):
                    if name=="old":
                        return predict_old(m,old,v,old_label,stop=stop)
                    return forecast(m,net if name=="standard" else acc,*v,at,limit=limit,stop=stop)
                key=(seed-101+batch*3+int(at==128))%len(ORDERS)
                order=ORDERS[key]
                if not batch:
                    t=C.now()
                    for name in order:
                        z=run(name,at+8)
                        del z
                    warmed+=C.now()-t
                records={}
                captures={}
                for name in order:
                    y,meta=timed(lambda:run(name))
                    assert meta["finite"] and not meta["violations"] and max(meta["residual"])<=32*np.finfo(np.float32).eps
                    a=C.now()
                    if name!="old":
                        captures[name]=freeze_cpu(y)
                    records[name]=dict(**meta,transfer_s=C.now()-a)
                    del y
                stats=same(captures["standard"],captures["fast"])
                del captures
                print("COMPARE",seed,batch,size,at,stats["all"],[round(records[k]["seconds"],3) for k in ("old","standard","fast")],flush=True)
                reported.append(dict(seed=seed,offset=batch*64,size=size,origin=at//4,limit=limit,order=order,
                                     equality=stats,perf=records))
    return dict(seed=seed,work_units=3*2*(128+1),scored_steps=3*(128+1)*(180+128),groups=reported,
                warm_s=warmed,seconds=C.now()-start,identical=all(x["equality"]["all"] for x in reported))
