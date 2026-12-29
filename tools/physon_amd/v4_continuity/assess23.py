"""Paired scores on actual structural forces and correctly timed, newly broken target bonds."""
import torch
from common import numpy,solid,estimate
from scenes import prepare,oracle
from actions19 import action,mount
from mechanics20 import run_volume
from reconcile20 import reconcile
from timing23 import run


def metrics(m,y,t):
    region=m.b<m.bound
    f=y["pair"][:,:,region]
    attenuation=y["loss"][:,:,region]
    step=torch.arange(160,device=m.device)[None,:,None]
    future=step>=96
    a=t["first"][:,region]
    b=y["first"][:,region]
    alive=a[:,None,:]>step
    predicted=b[:,None,:]>step
    initial=(a==0)[:,None,:]
    previous=((a>0)&(a<=96))[:,None,:]
    later=(a>96)[:,None,:]
    assert not (f*(~predicted)).any()
    assert torch.isfinite(f).all() and attenuation.min()>=0 and attenuation.max()<=1.
    cost=lambda mask:.01*(f*future*(~alive)*mask).double().sum((1,2))
    alive_support=(attenuation*alive*future).double().sum((1,2))/64.
    wrong=(~predicted&alive&future).sum((1,2))/64.
    x=(y["x"][:,:, :m.bound]-t["x"][:,:, :m.bound]).norm(dim=3)
    valid=(a>96)
    true=valid&(a<=160)
    pred=valid&(b>96)&(b<=160)
    matched=true&pred
    near=(a-b).abs()<=4
    all_true=(a>0)&(a<=160)
    all_pred=(b>0)&(b<=160)
    both=all_true&all_pred
    q=dict(tp=(matched&near).sum(1),same=matched.sum(1),truth=true.sum(1),pred=pred.sum(1),
           time_error=((a-b).abs()*matched).sum(1),offset=((b-a)*matched).sum(1),
           broad=both.sum(1),all_truth=all_true.sum(1),all_pred=all_pred.sum(1),
           excluded=((b>96)&(b<=160)&~valid).sum(1),premature=(true&(b<=96)).sum(1),
           all_timed=(both&near).sum(1),position=x[:,25:].mean((1,2)),last=x[:,-1].mean(1),
           initial=cost(initial),earlier=cost(previous),dynamic=cost(later),support=alive_support,
           hard=wrong,impulse=(y["impulse"]-t["impulse"]).abs(),new_gap=((a==0)&(b>0)).sum(1))
    q["leakage"]=q["initial"]+q["earlier"]+q["dynamic"]
    if "changes" in y:
        q["delay_steps"],q["accelerate"]=y["changes"].unbind(1)
    return q


def acquire(app,panel,split,start,n):
    m,rig,cut,p,d,survey=prepare(app,split,"breaks",panel,start,n)
    key="notch" if panel in ("long","joint") else "strike"
    g,pr,dref=mount(m,cut,p,oracle(d),key)
    truth=action(g,pr,dref,None,key)
    return m,rig,p,survey,g,pr,key,truth


def start_scene(app,split,panel,start,n,shared=None):
    m,rig,p,survey,g,pr,key,truth=acquire(app,panel,split,start,n) if shared is None else shared
    old,est=estimate(app,m,rig,p,survey)
    return g,pr,old,est,key,truth


def experiment(app,model,option,panel,split,start,n,keep_example=False,shared=None):
    m,p,old,est,key,truth=start_scene(app,split,panel,start,n,shared)
    net=solid(app)
    aux=app.primary.model("V")
    params=app.policy["volume"][1]
    rez={}
    errors=[float(truth["residual"].max())]
    paths={}
    for arm in ("original","direct","joint","timing"):
        if arm=="direct":
            y=run_volume(m,p,est,net,key)
        elif arm in ("original","joint"):
            q=old if arm=="original" else est
            y=reconcile(m,p,q,net,key,aux,params)
        else:
            y=run(m,p,est,net,aux,params,key,model,option)
        assert not y["violations"].any()
        scores=metrics(m,y,truth)
        errors.append(float(y["residual"].max()))
        rez.update({arm+"_"+k:numpy(v) for k,v in scores.items()})
        if keep_example:
            paths[arm]={k:y[k] for k in ("first","x","v","energy","impulse")}
        del y
    info=dict(shape=m.shape,b=len(p["x"]),key=key,cut=m.cut,max_residual=max(errors),paths=5)
    return rez,info,(m,truth,paths) if keep_example else None
