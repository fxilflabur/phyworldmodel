"""Each task compares all methods on the same three B64 blocks, under one GPU lease."""
import numpy as np
import torch
import core32 as C
from gate32 import R,digest
from run32 import configure
from engine32 import user_inputs
from measurex import scene,truth
from dynamicsb import AT,PATHS,QUOTAS,run
from sourcesb import build
from trainb import get_router,timed
from panelb import check,load_cases


def policies(seed,p):
    cfg=C.utc_job("design","caps",seed)
    assert cfg["original"]==p
    plan={name:p for name in PATHS}
    reuse={}
    for name,base in (("Acal","A0"),("Fcal","F0")):
        c=cfg["selected"][name]
        q={k:c[k] for k in ("scale","threshold")}
        plan[name]=q
        if q==p:
            reuse[name]=base
    return plan,reuse


@torch.no_grad()
def evaluate(job):
    assert 0<=job<15
    configure()
    seed=42+job%5
    offset=(job//5)*3
    start=C.now()
    lock=check()
    m,nets,f0,p,beta=build(seed)
    router=get_router(seed)
    policy,reuse=policies(seed,p)
    models={k:(f0 if k in ("F0","Fcal") else nets) for k in PATHS}
    active=[k for k in PATHS if k not in reuse]
    if seed%2:
        active.reverse()
    rows=[]
    records=[]
    warm_s=0.
    setup=C.now()-start
    for batch in range(offset,offset+3):
        t0=C.now()
        d=load_cases(batch)
        view=user_inputs(d,AT)
        rng=3310000+100*batch+seed
        loaded=C.now()
        if batch==offset:
            # One short preview for each code path, no target scoring.
            for kind in active:
                run(m,models[kind],view,policy[kind],beta,kind,router,rng,stop=84)
            warm_s=C.now()-loaded
        stats={"valid":truth(d)[1].cpu().numpy(),"mode":d["mode"].cpu().numpy()}
        perf={}
        shift=(batch+seed-42)%len(active)
        for kind in active[shift:]+active[:shift]:
            torch.cuda.reset_peak_memory_stats()
            y,meta=timed(lambda:run(m,models[kind],view,policy[kind],beta,kind,router,rng))
            quota=QUOTAS.get(kind,0)
            meta.update(reads=int(y["reads"]),eligible=int(y["eligible"]),routes=y["routes"],quota=quota)
            assert 0<=meta["reads"]<=min(64*180*quota,meta["eligible"])
            assert meta["routes"]==(11 if kind in ("gain256","reverse256") else 0)
            t=C.now()
            stats[kind]=scene(m,y,d,2.,AT)
            meta["score_s"]=C.now()-t
            perf[kind]=meta
            del y
        for name,k in reuse.items():
            stats[name]=stats[k]
        rows.append(stats)
        records.append(dict(offset=batch*64,load_s=loaded-t0,elapsed_s=C.now()-t0,paths=perf))
        print("GROUP",seed,batch,len(active),round(C.now()-t0,2),flush=True)
        del d,view
    f=C.S/f"stats/finalB_{job}.npz"
    with f.open("xb") as stream:
        np.savez_compressed(stream,**{k:np.concatenate([z[k] for z in rows]) for k in rows[0]})
    n=len(active)*192
    return dict(job=job,seed=seed,offset=64*offset,n=192,router=lock["weights"][f"u_{seed}.pt"],
                panel=digest(R/"holdout.json"),stats_sha=digest(f),reuse=reuse,policies=policy,work_units=n,
                scored_steps=n*180,setup_s=setup,warm_s=warm_s,groups=records,elapsed_s=C.now()-start)
