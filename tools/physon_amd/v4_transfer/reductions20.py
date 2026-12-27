"""Evaluation only. No target state enters an inference path."""
import torch
import numpy as np
from metrics14 import pack,score3
from metrics17 import aligned,inverse,stat15,vdist,force17
from volume13 import DATES


def families(x):
    return x.reshape(len(x)//2,2,*x.shape[1:]).mean(1)


def motion_metrics(m,y,d,case,trigger):
    if "local" not in y:
        y["local"]=y["x"].new_zeros(len(y["x"]),1,m.n,6)
    z,names,shape=stat15(m,y,dict(truth=d[case]))
    dates=trigger.new_tensor(DATES,dtype=torch.long)
    time=d["shock"][:,0]
    first=torch.where(trigger.bool(),dates[None],200).amin(1)
    target=(time[:,None]>=dates[None]).sum(1)
    end=dates[(target+1).clamp_max(len(dates)-1)]
    correct=(first>time)&(first<200)
    extra,cols=pack(ever=first<200,early=first<=time,by_two=correct&(first<=end),
                    immediate=correct&(first==dates[target]),found=correct,
                    delay_sum=torch.where(correct,first-time,0),number=trigger.float().sum(1),
                    late_start=time>=56,observed_onset=time)
    return families(np.column_stack((z,extra))),tuple(names)+tuple(cols),families(shape)


def fields(d,z):
    values,names=pack(**inverse(None,{"material":d["field"],"gap":d["gap"]},z))
    return families(values),names


def physical(m,y,t):
    a=y["x"][:,:, :m.bound]
    b=t["x"][:,:, :m.bound]
    _,local,_=aligned(a,b)
    shape=local.mean(-1)
    hidden=local[:,:,m.core].mean(-1)
    impulse=y["jumps"][...,2].sum(1)
    q=score3(y,t)
    matrix,names=pack(**q,shape=shape[:,25:].mean(1),hidden=hidden[:,25:].mean(1),
                      last_shape=shape[:,-1],intervention=impulse)
    return families(matrix),names,families(vdist(y["x"],t["x"]).double().cpu().numpy())


def volume(m,y,t):
    assert y["finite"] and not y["violations"].any()
    region=(m.b<m.bound)
    force=y["pair"][:,:,region]
    attenuation=y["loss"][:,:,region]
    steps=torch.arange(160,device=m.device)[None,:,None]
    actual=t["first"][:,region]
    first=y["first"][:,region]
    alive=actual[:,None]>steps
    initial=(actual==0)[:,None]
    early=((actual>0)&(actual<=96))[:,None]&~alive
    late=(actual>96)[:,None]&~alive
    assert not (force*(first[:,None]<=steps)).any()
    assert attenuation.min()>=0 and attenuation.max()<=1. and force.isfinite().all()
    full=torch.stack([v.double().sum(2) for v in (force*initial,force*early,force*late,attenuation*alive)],-1)
    trace=full[:,96:]
    misses=trace[:,:,:3].sum(-1)
    loss=trace[:,:,3]
    true_event=(actual>0)&(actual<=160)
    pred_event=(first>0)&(first<=160)
    future=true_event&(actual>96)
    later=pred_event&(first>96)&(actual>96)
    both=pred_event&true_event
    j=score3(y,t)
    metrics=dict(leakage=.01*misses.sum(1),support=loss.mean(1),drag159=misses[:,-1],lost159=loss[:,-1],
                initial=.01*trace[...,0].sum(1),earlier=.01*trace[...,1].sum(1),later=.01*trace[...,2].sum(1),
                full_integral=.01*full[...,:3].sum((1,2)),full_support=full[...,3].mean(1),
                hard=(alive[:,96:]&(first[:,None]<=steps[:,96:])).double().sum(2).mean(1),
                existing=((actual==0)&(first>0)).sum(1),spurious=((first==0)&(actual>0)).sum(1),
                tp=both.sum(1),fp=(pred_event&~true_event).sum(1),fn=(true_event&~pred_event).sum(1),
                ft=(later&future).sum(1),ff=(later&~future).sum(1),fm=(future&~later).sum(1),
                late_error=((first-actual).abs()*both).sum(1),
                **{k:j[k] for k in ("pos","vel","j_err","impulse","kin_abs","window")})
    # Also retain the two unpooled support losses for per-specimen tail counts.
    values,names=pack(**metrics)
    losses=metrics["support"].view(-1,2).cpu().numpy()
    return np.column_stack((families(values),losses)),names+("twin0","twin1"),families(full.cpu().numpy())


def planar(m,y,d):
    v,n,trace=force17(m,y,d)
    assert y["finite"] and not y["violations"].any() and not (y["cause"]==3).any()
    return v,n,trace
