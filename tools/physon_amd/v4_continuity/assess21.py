"""Formal paired evaluation of new alerts and post-cutoff motion, with a packet-order audit."""
import torch
from common import numpy,solid,estimate
from volume13 import DATES
from motion_data import recorded,repeats
from events21 import alarms,available,explicit,predictor
from forecast21 import Observer,previous
from scoring21 import matches


def motion(m,y,t):
    region=lambda a:a[:,25:,:m.bound]
    dx=region(y["x"])-region(t["x"])
    dv=region(y["v"])-region(t["v"])
    shape=dx-dx.mean(2,keepdim=True)
    a=y["first"][:,m.b<m.bound]
    b=t["first"][:,m.b<m.bound]
    pred=(a>0)&(a<=160)
    actual=(b>0)&(b<=160)
    return dict(position=dx.norm(dim=-1).mean((1,2)),last=dx[:,-1].norm(dim=2).mean(1),
                velocity=dv.norm(dim=-1).mean((1,2)),center=shape.norm(dim=-1).mean((1,2)),
                impulse=(y["impulse"]-t["impulse"]).abs(),tp=(pred&actual).sum(1),pred=pred.sum(1),
                actual=actual.sum(1),corr=y["correction"].abs())


def experiment(app,model,policy,panel,split,start,n,keep_example=False,ablate=False):
    m,rig,public,survey,times,truth,images=recorded(app,split,panel,start,n)
    _,z0=estimate(app,m,rig,public,survey)
    p,est=repeats(public,4),repeats(z0,4)
    th=policy["events"][0]
    tracker=Observer(app,m,rig,p,est,model,th)
    for image in images:
        tracker.push(image)
    ours,nominal,log,x=tracker.finish()
    valid=log[...,2].bool()
    assert torch.equal(available(x),valid)
    new=log[...,0].bool()
    assert not (new&~valid).any()
    opt=policy["explicit"]
    baseline=explicit(x)[("curvature","velocity","amplitude").index(opt)]
    rule=alarms(baseline,valid,policy[opt][0])
    old,latch=previous(app,m,rig,p,est,images)
    pred=dict(dry=nominal,old=old,stream=ours)
    if ablate:
        alternate=Observer(app,m,rig,p,est,model,th,"absolute")
        for image in images:
            alternate.push(image)
        y,_,a,_=alternate.finish()
        assert torch.equal(log,a)
        pred["absolute"]=y
    if panel=="blank":
        assert not (rule|new|latch).any()
        for path in pred.values():
            assert torch.equal(path["x"],nominal["x"]) and torch.equal(path["v"],nominal["v"])
    metrics={}
    for method,fire in (("explicit",rule),("events",new),("first",latch)):
        q=matches(fire,times)
        metrics.update({method+"_"+k:numpy(v) for k,v in q.items()})
    for method,path in pred.items():
        q=motion(m,path,truth)
        metrics.update({method+"_"+k:numpy(v) for k,v in q.items()})
    metrics["valid"]=numpy(valid.sum(1))
    metrics["active"]=numpy(log[...,3].sum(1))
    metrics={k:v.reshape(-1,4) for k,v in metrics.items()}
    residual=max(float(y["residual"].max()) for y in [truth,*pred.values()])
    info=dict(b=len(p["x"]),paths=1+2+2+int(ablate)*2,max_residual=residual)
    return metrics,info,(m,truth,pred,times,rule,new,latch,log,x,images) if keep_example else None
