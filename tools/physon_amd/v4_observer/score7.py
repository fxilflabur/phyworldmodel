"""Precommitted paired evaluation with per-source metrics and independent ledger lineage."""
import numpy as np
import torch
import core32 as C
from inputs7 import PRIORS,SEEDS,load_core,data
from learn7 import reload_observer
from gate32 import R,S,read,digest
from world4 import strict
from physics4 import prepare_mesh
from observer7 import prior_view
from engine7 import predict,Policy
from calibrate7 import choice
from pilot7 import elapsed,accelerated,packets
from metrics7 import score,packet_score
from panel7 import TAGS,RUNS,check


def assignment(job):
    assert job in range(32)
    return PRIORS[job%2],SEEDS[job//2%8],tuple(range(4)) if job<16 else (4,5,6)


def routes(label,source):
    if label=="OPEN":
        return label,[]
    medium,key=label.split("_")
    series=source[medium]
    return key,series[-1:] if key=="LAST" else series


@torch.no_grad()
def evaluate(job):
    strict()
    t0=C.now()
    lock=check()
    parent,seed,blocks=assignment(job)
    info=read(R/"panel.json")
    assert info["lock"]==digest(R/"lock.json")
    m=prepare_mesh(C.Mesh())
    model=load_core(parent,seed,accelerated())
    obs=reload_observer(parent,seed)
    cfg=Policy(**lock["policies"][parent])
    assert choice(parent)==cfg and lock["weights"][f"{parent}_{seed}.pt"]==digest(S/f"models/{parent}_{seed}.pt")
    setup=C.now()-t0
    rows=[]
    logs=[]
    warm=0.
    for b in blocks:
        group,start=RUNS[b]
        tick=C.now()
        d=data(group,start)
        view=prior_view(d)
        loaded=C.now()
        source={tag:packets(m,d,link) for tag,link in (("X",False),("XB",True))}
        for p,q in zip(source["X"],source["XB"]):
            assert torch.equal(p.seen,q.seen) and torch.equal(p.xy,q.xy) and not p.known.any()
        packed=C.now()
        order=list(TAGS)
        shift=(seed-101+3*b+int(parent=="FT6"))%len(TAGS)
        order=order[shift:]+order[:shift]
        if (b+seed)%2:
            order.reverse()
        if b==blocks[0]:
            for key in ("K","N","I","M"):
                w=predict(m,model,obs,view,source["XB"][:1],key,cfg,stop=37)
                del w
            warm=C.now()-packed
        tensors=dict(mode=d["mode"].cpu().numpy())
        timers={}
        for label in order:
            key,series=routes(label,source)
            y,t=elapsed(lambda:predict(m,model,obs,view,series,key,cfg))
            a=C.now()
            tensors[label]=score(y,d).cpu().numpy()
            if series:
                tensors[label+"_pkt"]=packet_score(m,y,d,series).cpu().numpy()
            t["scoring_s"]=C.now()-a
            t["frames"]=len(y["x"][0])
            t["updates"]=len(series)
            assert t["frames"]==33 and not any(t["violations"])
            timers[label]=t
            del y
        rows.append(tensors)
        logs.append(dict(batch=b,group=group,offset=start,paths=timers,order=order,
                         load_s=loaded-tick,sensor_s=packed-loaded,seconds=C.now()-tick))
        print("OBSERVED",parent,seed,b,round(C.now()-tick,3),flush=True)
        del d,source,view
    f=S/f"stats/observer_{job}.npz"
    with f.open("xb") as fp:
        np.savez_compressed(fp,**{k:np.concatenate([z[k] for z in rows]) for k in rows[0]})
    units=64*len(blocks)*len(TAGS)
    return dict(parent=parent,seed=seed,blocks=blocks,logs=logs,score_hash=digest(f),accelerated=accelerated(),
                panel=digest(R/"panel.json"),work_units=units,scored_steps=units*128,setup_s=setup,
                warmup=warm,seconds=C.now()-t0)
