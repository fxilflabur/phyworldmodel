"""Typed frozen prediction jobs. No hypothesis selection from the action outcomes."""
import numpy as np
import torch
from gate32 import W,R,S,digest,read
from parents20 import C,strict,packets,prior_view
from seal20 import sealed,inputs,fetch
from layout20 import METHODS,assignment,SHARDS
from families20 import geometry,design
from routes20 import load_models,motion,internal,plane,online
from policy20 import run_sheet
from fork17 import unique
from actions19 import action
from interior19 import estimate
from grid19 import observe


def warm(part,mdl,geom,d,packet,opt):
    if part=="P":
        run_sheet(*mdl[:3],prior_view(d),packets(mdl[0],d,True),mdl[-1],opt["plane"])
    elif part=="B":
        m,rig,_=geom
        x=observe(m,rig,d["prior"],mdl["net"],packet,True)
        item=estimate(m,mdl["field"],x,d["prior"],opt["prior"],opt["decode"])
        action(m,d["prior"],item,mdl["net"],"strike")
    else:
        _,item=unique(mdl,d["prior"],packet[0],mdl["pre"])
        online(mdl,d["prior"],item,packet[1]["still"],opt)


@torch.no_grad()
def evaluate(part,index):
    strict()
    opt=sealed()["policy"]
    seed,jobs=assignment(part,index)
    start=C.now()
    model=load_models(part,seed,True)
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
            z=internal(model,geom,d,packet,opt)
        else:
            z=plane(model,d,opt)
        assert all(np.isfinite(a).all() for k in ("values","series") for a in z[k].values())
        expected=METHODS[part]+(METHODS["V"] if part=="B" else ())
        assert set(z["values"])==set(expected) and z["saved"]>=0
        assert all(q.get("finite",True) and q.get("excess",0.)<=.001 for q in z["logs"].values())
        logs.append(dict(block=i,group=g,j=j,read_s=mid-begin,sensor_s=pre-mid,seconds=C.now()-now,
                        input_hash=h,paths=z["logs"],forecast=z["forward"],steps=z["steps"],saved=z["saved"]))
        print("SCORED",part,index,seed,g,j,round(C.now()-begin,3),flush=True)
        metrics.append(z)
        del packet,d
    payload=dict(columns=np.array(metrics[0]["columns"]),layout=np.concatenate([z["code"] for z in metrics]))
    for field,prefix in (("values",""),("series","curve_")):
        for name in metrics[0][field]:
            payload[prefix+name]=np.concatenate([u[field][name] for u in metrics])
    if part=="B":
        payload["volume_columns"]=np.array(metrics[0]["vnames"])
        for key in ("old","enhanced","post"):
            # Old fixed-size heads are evaluated only on the original shape.
            payload["diagnostic_"+key]=np.concatenate([u["extra"].get(key,np.full_like(u["extra"]["post"],-1.)) for u in metrics])
    f=S/f"stats/transfer{part}_{index}.npz"
    tick=C.now()
    with f.open("xb") as output:
        np.savez_compressed(output,**payload)
    h=digest(f)
    return dict(part=part,index=index,seed=seed,blocks=jobs,logs=logs,work_units=64*sum(u["forward"] for u in metrics),
                scored_steps=64*sum(u["steps"] for u in metrics),saved_steps=64*sum(u["saved"] for u in metrics),
                setup=setup,warmup=elapsed,wall=C.now()-start,save_s=C.now()-tick,name=f.name,sha=h,panel=digest(R/"panel.json"))
