"""Calibration must use the calibration split; no confirmation source in this module."""
import os
import math
from pathlib import Path
import numpy as np
import torch
from gate32 import W,S,R,read,digest
from load4 import data,restore,inputs,prepare_mesh,timed
from world4 import strict,forecast
from measurex import scene,truth, HORIZONS
from aggregatex import combine
import core32 as C

LIMITS=(.125,.25,.4,.65,1.,1.6,2.8)
SCALES=(.25,.5,1.,2.,4.,8.,16.,32.,64.)
SCALE_REF={76:(.0025,.009,.021,.016,.009,.65),128:(.003,.007,.012,.014,.006,.25)}
COEF=(.10,.20,.25,.20,.10,.15)


def curve(y,d,at):
    steps=torch.tensor([4,8,16,24,32]+([45] if at==76 else []),device=d["x"].device)*4
    m=(d["first"]>at)[:,None]
    t=d["first"][:,None]<=at+steps[None,:,None]
    h=y["cum"][:,steps]
    losses=[]
    for s in SCALES:
        p=(-torch.expm1(-h*s)).clamp(1.e-6,1.-1.e-6)
        ll=(torch.where(t,-p.log(),-torch.log1p(-p))*m).double().sum()
        losses.append(ll/(m.sum()*len(steps)))
    vals=torch.stack(losses).cpu().tolist()
    assert np.isfinite(vals).all()
    return dict(scale=SCALES[int(np.argmin(vals))],nll=vals)


def summarize(m,d,y,at,scale):
    a=scene(m,y,d,scale,at)
    ok=truth(d,at)[1].cpu().numpy()
    assert all(ok.sum(0)>0)
    pts={label:combine(a[ok[:,j],j]) for j,label in enumerate(HORIZONS)}
    end=pts["end"]
    metrics=(pts["after8"]["pos"],pts["after16"]["pos"],end["pos"],end["vel"],end["whole_pos"],1.-(end["f1"] or 0.))
    score=sum(v*c/n for v,c,n in zip(metrics,COEF,SCALE_REF[at]))
    assert math.isfinite(score)
    return dict(criteria=score,valid=ok.sum(0).tolist(),p8=metrics[0],p16=metrics[1],end=metrics[2],
                v16=pts["after16"]["vel"],velocity=metrics[3],window=metrics[4],f1=end["f1"] or 0.,
                f16=pts["after16"]["f1"] or 0.,cross=end["cross_f1"] or 0.,nll=end["nll"],
                fp=end["fp"],fn=end["fn"],true=end["true"],given=end["given"])


def calibration(m,model,view,at,access,reference,executor):
    records=[]
    for limit in LIMITS:
        y,timing=timed(lambda:executor(m,model,*view,at,limit=limit,access=access))
        prob=curve(y,reference,at)
        v=summarize(m,reference,y,at,prob["scale"])
        records.append(dict(limit=limit,**prob,score=v,timing=timing))
        print("LIMIT",at,limit,round(v["criteria"],5),round(v["end"],6),round(v["f1"],5),flush=True)
        del y
    choice=min(records,key=lambda a:(a["score"]["criteria"],a["limit"]))
    return dict(limit=choice["limit"],scale=choice["scale"],grid=records)


def study(code,seed,phase,executor=forecast,loader=restore):
    assert not (R/"frozen.json").exists()
    strict()
    start=C.now()
    m=prepare_mesh(C.Mesh())
    model,access,q=loader(code,seed,phase)
    cal,dev=data("cal"),data("dev")
    load=C.now()-start
    results={}
    logs=[]
    for at in (76,128):
        view=inputs(cal,at)
        y=executor(m,model,*view,at,limit=.4,access=access,stop=at+8)
        del y
        choice=calibration(m,model,view,at,access,cal,executor)
        logs.extend(z["timing"] for z in choice["grid"])
        dev_view=inputs(dev,at)
        evaluated={}
        for commit,arm in [(True,"write"),(False,"record")]:
            y,timing=timed(lambda:executor(m,model,*dev_view,at,limit=choice["limit"],commit=commit,access=access))
            v=summarize(m,dev,y,at,choice["scale"])
            logs.append(timing)
            evaluated[arm]=dict(**v,timing=timing)
            print("DEV",code,seed,at,arm,round(v["end"],6),round(v["velocity"],6),round(v["f1"],4),flush=True)
            del y
        results[str(at)]=dict(calibration=choice,dev=evaluated)
    controls={k:{t:z["calibration"][t] for t in ("limit","scale")} for k,z in results.items()}
    loss=sum(v["dev"]["write"]["criteria"] for v in results.values())/2.
    assert all(z["violations"]==0 and z["finite"] for z in logs)
    return dict(phase=phase,model=code,seed=seed,weights=q["weights"],controls=controls,summary=results,
                objective=loss,load_s=load,elapsed_s=C.now()-start,work_units=sum(z["n"] for z in logs),
                source=["cal","dev"],scales=SCALES,limits=LIMITS)


@torch.no_grad()
def screen(code,seed,graph):
    assert read(R/"interface-r2/checkFT_201.json")["result"]["status"]=="PASS"
    phase=os.environ.get("FT_TRAIN_GROUP","screen")
    return study(code,seed,phase)
