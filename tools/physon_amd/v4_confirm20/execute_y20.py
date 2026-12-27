"""Evaluate each independent shard with frozen controls."""
import numpy as np
import torch
from gate32 import W,R,S,digest,read
from import20 import C,strict
from parents20 import prior_view,packets
from confirm_y20 import sealed,inputs,fetch
from design_y20 import METHODS,assignment,SHARDS
from families20 import geometry,design
from routes_y20 import system,motion,volume,plate,variants,watch
from safe20 import run
from fork17 import unique
from actions19 import action


def warm(part,mdl,geom,d,packet,opt):
    if part=="P":
        run(*mdl[:3],prior_view(d),packets(mdl[0],d,True),mdl[-1],opt["dynamic"])
    elif part=="B":
        p=d["prior"]
        item=variants(mdl,geom,p,packet,opt)
        action(geom[0],p,item["joint"],mdl["net"],"strike")
    else:
        _,item=unique(mdl,d["prior"],packet[0],mdl["pre"])
        watch(mdl,d["prior"],item,packet[1]["still"],opt)


@torch.no_grad()
def evaluate(part,index):
    strict()
    opt=sealed()["policy"]
    seed,jobs=assignment(part,index)
    start=C.now()
    model=system(part,seed,True)
    setup=C.now()-start
    metrics=[]
    logs=[]
    for t,i in enumerate(jobs):
        g,j=SHARDS[part][i]
        begin=C.now()
        d=fetch(part,i)
        geom=geometry(design(part,g,j)[0]) if part!="P" else None
        mid=C.now()
        packet,h=inputs(part,d,geom,g,j)
        assert h==read(R/f"new/new{part}_{i}.json")["result"]["input_hash"]
        pre=C.now()
        if t==0:
            warm(part,model,geom,d,packet,opt)
            elapsed=C.now()-pre
        now=C.now()
        if part=="A":
            z=motion(model,d,packet,opt)
        elif part=="B":
            z=volume(model,geom,d,packet,opt)
        else:
            z=plate(model,d,opt)
        assert all(np.isfinite(a).all() for k in ("values","series") for a in z[k].values())
        expected=METHODS[part]
        assert set(z["values"])==set(expected) and z["saved"]>=0
        assert all(q.get("finite",True) and q.get("max_gap",0.)<=.001 for q in z["logs"].values())
        logs.append(dict(block=i,group=g,j=j,read_s=mid-begin,sensor_s=pre-mid,seconds=C.now()-now,
                        input_hash=h,paths=z["logs"],forecast=z["paths"],steps=z["steps"],saved=z["saved"]))
        print("SCORED",part,index,seed,g,j,round(C.now()-begin,3),flush=True)
        metrics.append(z)
        del packet,d
    payload=dict(columns=np.array(metrics[0]["columns"]),layout=np.concatenate([z["layout"] for z in metrics]))
    for field,prefix in (("values",""),("series","curve_")):
        for name in metrics[0][field]:
            payload[prefix+name]=np.concatenate([u[field][name] for u in metrics])
    f=S/f"stats/retest{part}_{index}.npz"
    tick=C.now()
    with f.open("xb") as output:
        np.savez_compressed(output,**payload)
    h=digest(f)
    return dict(part=part,index=index,seed=seed,blocks=jobs,logs=logs,work_units=64*sum(u["paths"] for u in metrics),
                scored_steps=64*sum(u["steps"] for u in metrics),saved_steps=64*sum(u["saved"] for u in metrics),
                setup=setup,warmup=elapsed,wall=C.now()-start,save_s=C.now()-tick,name=f.name,sha=h,panel=digest(R/"panel.json"))
