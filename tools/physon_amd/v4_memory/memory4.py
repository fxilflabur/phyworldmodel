"""Independent peak memory check using the locked numerical implementation and fresh sources."""
from pathlib import Path
import os
import torch
import numpy as np
from gate32 import R,W,S,digest,persist,read,success
import core32 as C
from controls4 import FW,WS
from datax import Reference,schedule
from paired4 import load_net
from world4 import strict,forecast
from physics4 import prepare_mesh,inputs
from load4 import timed,data
from legacy4 import restore_old,predict_old
from chunked import chunked
from full_run import same
from compare_fast import settings
from validate_fast import ORDERS

CONFIG=2026124102
START=2210000
FA=Path(os.environ["FA"])
PIN="7ed5e58f272eb4c8e733c66d3b7c5048ec249117d5143718aac53dcf7752af6e"


def pinned():
    f=FA/"records/fast.json"
    assert digest(f)==PIN
    r=read(f)
    for k,h in r["scripts"].items():
        assert digest(FA/k)==h
    assert read(FA/"records/tables/summary.json")["approved"]
    return r["config"]


@torch.no_grad()
def develop(seed):
    strict()
    config=pinned()
    m=prepare_mesh(C.Mesh())
    d=data("dev")
    base=load_net(seed)
    old=restore_old(m,seed)
    methods=("standard","old","unchanged","prefix","decoder32","decoder16")
    scores={}
    for at in (76,128):
        v=inputs(d,at)
        limit=settings(seed,at)["limit"]
        info={}
        for opt in methods:
            net=base if opt in ("standard","old") else chunked(base,config,opt)
            def task(stop=256):
                if opt=="old":
                    return predict_old(m,old,v,"risk19" if at==76 else "hybrid32",stop=stop)
                return forecast(m,net,*v,at,limit=limit,stop=stop)
            warm=task(at+8)
            del warm
            y,meta=timed(task)
            host=freeze_cpu(y) if opt!="old" else None
            del y,net
            if opt=="standard":
                ref=host
            match=same(host,ref) if host is not None else None
            info[opt]=dict(stats=meta,equality=match)
            print("MEM",at,opt,round(meta["seconds"],4),round(meta["peak"],2),match["all"] if match else "-",flush=True)
            del host
        del ref
        scores[str(at)]=info
    eligible=[]
    for opt in methods[2:]:
        totals=[]
        for v in scores.values():
            t=v[opt]["stats"]
            if v[opt]["equality"]["all"] and t["seconds"]<=2*v["old"]["stats"]["seconds"] and t["peak"]<=2*v["old"]["stats"]["peak"]:
                totals.append(t["seconds"]/v["old"]["stats"]["seconds"])
        if len(totals)==2:
            eligible.append([sum(totals),opt])
    pick=min(eligible)[1] if eligible else None
    return dict(phase="dev",seed=seed,matches=scores,config=config,candidates=eligible,choice=pick,work_units=64*12)


def lock():
    q=read(R/"dev/devMem_101.json")["result"]
    assert q["choice"] and q["config"]==pinned()
    assert not (W/"prefixes").exists()
    files={str(f.relative_to(W)):digest(f) for folder in ("src","protocol") for f in (W/folder).glob("*") if f.is_file()}
    persist("lock",dict(prior=PIN,config=q["config"],option=q["choice"],start=START,seed=CONFIG,
                        programs=files,seeds=list(range(101,117)),n=128))
    print("MEMORY LOCK",q["choice"],flush=True)


def check():
    lock=read(R/"lock.json")
    assert lock["prior"]==PIN and lock["config"]==pinned()
    for k,h in lock["programs"].items():
        assert digest(W/k)==h
    return lock


@torch.no_grad()
def generate():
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
def measure(seed):
    q=check()
    assert seed in q["seeds"]
    assert success("samples",1)["registered"]>q["at"]
    strict()
    start=C.now()
    m=prepare_mesh(C.Mesh())
    net=load_net(seed)
    acc=chunked(net,q["config"],q["option"])
    old=restore_old(m,seed)
    assert all(torch.equal(a,b) for a,b in zip(net.parameters(),acc.parameters()))
    reported=[]
    warmed=0.
    for batch in (0,1):
        full=get_input(batch)
        for size in (64,):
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
    return dict(seed=seed,work_units=3*2*(128),scored_steps=3*(128)*(180+128),groups=reported,
                warm_s=warmed,seconds=C.now()-start,identical=all(x["equality"]["all"] for x in reported))
