"""Pair each alert with at most one event. All label access lives in scoring functions."""
import torch
import numpy as np
from volume13 import DATES
from events21 import alarms,explicit,available,predictor


def matches(events,times):
    if times.shape[1]!=2 or events.shape[-1]!=8:
        raise ValueError("Expected two clock slots and eight exposure slots")
    dates=times.new_tensor(DATES)
    # Reference shocks occur after any simultaneous measurement. The windows are disjoint by design.
    ix=(dates[None,None,:]<=times[:,:,None]).sum(2)
    allowed=(torch.arange(8,device=times.device)[None,None,:]-ix[:,:,None])
    good=(allowed>=0)&(allowed<2)
    if (good[:,0]&good[:,1]).any():
        raise ValueError("Overlapping match windows")
    paired=(events[...,None,:]&good).any(-1)
    late=(events[...,None,:]&good&(allowed==1)).any(-1)
    first,second=paired.unbind(-1)
    extra=events.sum(-1)-paired.long().sum(-1)
    result=dict(hit1=first,hit2=second,both=first&second,any=events.any(-1),late=late[...,1],
                count=events.sum(-1),extra=extra,over=extra>0,early=(events&(dates<=times.min(1).values[:,None])).any(-1))
    return {k:v.float() for k,v in result.items()}


def proposed(d,model):
    x=d["signal"].float()
    scores=[]
    for v in x.split(64):
        scores.append(predictor(model(v)[0]))
    return torch.cat(scores)


def tune(scores,valid,times,thresholds):
    rows=[]
    for grid in thresholds.split(64):
        fire=alarms(scores[None],valid[None],grid[:,None,None])
        q=matches(fire,times)
        fp=q["any"][:,::4].mean(1)
        rec1=q["hit1"][:,1::4].mean(1)
        rec2=q["hit2"][:,2::4].mean(1)
        single=q["hit2"][:,3::4].mean(1)
        both=q["both"][:,2::4].mean(1)
        fp1=(q["over"][:,1::4].mean(1)+q["over"][:,3::4].mean(1))*.5
        # Both competing methods optimize the same criterion, including single-event false alarms.
        value=.3*rec1+.35*rec2+.15*single+.2*both-.65*fp1-.35*fp
        value=torch.where(fp<=.032,value,value-5.-fp)
        rows.append(torch.stack((grid,value,fp,rec1,rec2,single,both,fp1),1))
    return torch.cat(rows)


def calibrate(d,models):
    valid=available(d["signal"].float())
    times=d["times"]
    out={}
    variants=dict(zip(("curvature","velocity","amplitude"),explicit(d["signal"].float())))
    candidates=[]
    for name,scores in variants.items():
        grid=torch.linspace(0.,8.,1001,device=times.device)
        raw=tune(scores,valid,times,grid)
        winner=raw[raw[:,1].argmax()]
        candidates.append((float(winner[1]),name))
        out[name]=winner.tolist()
    learned=torch.cat([proposed(d,model) for model in models])
    raw=tune(learned,valid.repeat(len(models),1),times.repeat(len(models),1),
             torch.linspace(.001,1.,500,device=times.device))
    out["events"]=raw[raw[:,1].argmax()].tolist()
    out["explicit"]=max(candidates)[1]
    out["fields"]=["threshold","objective","quiet_false","first_only","second_in_double",
                   "second_only","both_in_double","single_any_extra"]
    return out
