"""Blind rollouts with complete, truncated or absent damage measurements at origin 32."""
import numpy as np
import torch
from gate32 import S,R,read,digest
import core32 as C
from load4 import timed
from physics4 import inputs,prepare_mesh
from transformer4 import FullTransformer
from world4 import strict,forecast
from train_sensor import restore_old
from sensor import SensorTransformer,observed_prefix
from source_sensor import TAGS,SEEDS,cases,check
from measurex import truth,scene


def load_all(seed,q):
    models={"raw":restore_old(seed)}
    for k,net in (("fill",FullTransformer("C")),("mark",SensorTransformer())):
        p=S/f"models/{k}_{seed}.pt"
        assert digest(p)==q["weights"][p.name]
        net.load_state_dict(C.pack(p),strict=True)
        models[k]=net.eval().requires_grad_(False).cuda()
    return models


def run(m,models,views,method,stop=256):
    view,variant=method.split("_") if "_" in method else ("full","raw")
    model=models[variant]
    if variant=="mark":
        model.observation=view
    return forecast(m,model,*views[view],128,limit=1.,stop=stop)


@torch.no_grad()
def score(seed):
    assert seed in SEEDS
    strict()
    start=C.now()
    q=check(False)
    m=prepare_mesh(C.Mesh())
    models=load_all(seed,q)
    setup=C.now()-start
    results=[]
    logs=[]
    warm=0.
    for b in range(5):
        t=C.now()
        d=cases(b)
        ref=inputs(d,128)
        views={tag:observed_prefix(ref,tag) for tag in ("full","gap","none")}
        loaded=C.now()-t
        if b==0:
            t0=C.now()
            for method in TAGS:
                y=run(m,models,views,method,136)
                del y
            warm=C.now()-t0
        data={"mode":d["mode"].cpu().numpy(),"valid":truth(d,128)[1].cpu().numpy()}
        shift=(seed-101+b)%len(TAGS)
        order=TAGS[shift:]+TAGS[:shift]
        if seed%2:
            order=order[::-1]
        timers={}
        for method in order:
            y,stats=timed(lambda:run(m,models,views,method))
            t0=C.now()
            assert stats["n"]==64 and stats["steps"]==128 and stats["finite"] and stats["violations"]==0
            data[method]=scene(m,y,d,None,128)
            timers[method]=dict(**stats,score_s=C.now()-t0)
            del y
        results.append(data)
        logs.append(dict(batch=b,n=64,paths=timers,load_s=loaded,elapsed_s=C.now()-t))
        print("PANEL",seed,b,round(C.now()-t,3),flush=True)
        del ref,d,views
    f=S/f"stats/sensor_{seed}.npz"
    with f.open("xb") as h:
        np.savez_compressed(h,**{k:np.concatenate([row[k] for row in results]) for k in results[0]})
    return dict(seed=seed,n=320,work_units=320*7,scored_steps=320*7*128,stats_sha=digest(f),groups=logs,
                panel=digest(R/"panel.json"),limit=1.,setup_s=setup,warm_s=warm,elapsed_s=C.now()-start)
