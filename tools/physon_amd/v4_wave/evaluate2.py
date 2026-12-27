"""Run 2-D paired controls. Labels stay on the scoring side, outside Observer state."""
import numpy as np
import torch
import core32 as C
from gate32 import R,S,read,digest
from trial7d import build
from world4 import strict
from observer7 import prior_view
from engine7 import predict
from pilot7 import packets,elapsed
from paper import load,TEST
from confidence8 import rollout,settings,evaluate
from quality9 import render,readings,simulate,tracker,MODES,VISION
from metrics7 import score

PATH8=tuple(t+"_"+k for t in ("X","XB") for k in ("HR","HOLD","REVISE","ENERGY"))
PATH9=("OPEN",*VISION)


def order(tags,seed,batch):
    j=(seed-101+3*batch)%len(tags)
    options=tags[j:]+tags[:j]
    return options[::-1] if (seed+batch)%2 else options


@torch.no_grad()
def launch(arm,job):
    from gatewave import assignment,sealed
    strict()
    t0=C.now()
    q=sealed()
    seed,batches=assignment(job)
    m,base,paths=build(seed)
    entry=paths["HR"]
    rule=settings()
    visual=arm=="score9"
    tags=PATH9 if visual else PATH8
    if visual:
        models={k:tracker(seed,k) for k in MODES}
        models.update(A=None,VD8=models["VD"])
    setup=C.now()-t0
    metrics=[]
    logs=[]
    warmup=0.
    for index,b in enumerate(batches):
        group,start=TEST[b]
        tick=C.now()
        d=load(group,start)
        view=prior_view(d)
        ready=C.now()
        if visual:
            frames,flags=render(d,group,start)
        else:
            inputs={name:packets(m,d,name=="XB") for name in ("X","XB")}
            assert all(torch.equal(x.xy,y.xy) and torch.equal(x.seen,y.seen) for x,y in zip(*inputs.values()))
        scan=C.now()
        if index==0:
            if visual:
                for key in MODES:
                    from tracker9 import VideoInput
                    h=VideoInput(view[0]["x"][:,-1],frames[0],models[key],key)
                    h.packet(m,view[0]["x"][:,-1],frames[1])
            w=rollout(m,base,entry,view,[],"ENERGY",rule,stop=34)
            del w
            warmup=C.now()-scan
        rows=dict(layout=d["mode"].cpu().numpy())
        elapsed_by_method={}
        seq=order(tags,seed,b)
        for k in seq:
            if k=="OPEN":
                run=lambda:predict(m,base,None,view,[],"OPEN")
            elif visual:
                code="VD" if k=="VD8" else k
                run=lambda:simulate(m,base,entry,view,frames,models[k],code,rule if k=="VD8" else None)
            else:
                condition,action=k.split("_")
                run=lambda:rollout(m,base,entry,view,inputs[condition],action,rule)
            z,cost=elapsed(run)
            mark=C.now()
            rows[k]=score(z,d).cpu().numpy() if visual else evaluate(z,d)
            rows[k+"_curve"]=(z["x"][:,1:]-d["x"][:,33:]).norm(dim=-1).mean(-1).cpu().numpy()
            if visual and k!="OPEN":
                rows[k+"_sensor"]=readings(d,z,flags,k)
            elapsed_by_method[k]=dict(**cost,post_s=C.now()-mark)
            del z
        logs.append(dict(batch=b,group=group,order=seq,paths=elapsed_by_method,read_s=ready-tick,
                         sensor_s=scan-ready,seconds=C.now()-tick))
        metrics.append(rows)
        if visual:
            del frames,flags
        else:
            del inputs
        del d,view
        print(arm,job,b,group,round(C.now()-tick,3),flush=True)
    f=S/f"stats/{arm}_{job}.npz"
    with f.open("xb") as fp:
        np.savez_compressed(fp,**{k:np.concatenate([v[k] for v in metrics]) for k in metrics[0]})
    units=len(batches)*64*len(tags)
    return dict(stage="FT9" if visual else "FT8",seed=seed,blocks=batches,logs=logs,warmup=warmup,
                hash=digest(f),panel=digest(R/"panel.json"),work_units=units,scored_steps=units*128,
                setup=setup,seconds=C.now()-t0)
