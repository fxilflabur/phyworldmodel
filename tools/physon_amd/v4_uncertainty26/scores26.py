"""Offline scoring. The forecast is complete before this module reads a reference."""
import torch
from common import numpy
from bank26 import PRIOR
from state26 import future


def tally(m,y,ref):
    assert y["x"].shape[1]==21 and ref["x"].shape[1]==41
    valid_region=m.b<m.bound
    a=ref["first"][:,valid_region]
    b=y["first"][:,valid_region]
    valid=a>96
    true=valid&(a<=160)
    pred=(b>96)&(b<=160)
    matched=true&pred
    distance=(a-b).abs()
    steps=torch.arange(96,160,device=m.device)[None,:,None]
    force=y["pair"][:,:,valid_region]
    discount=y["loss"][:,:,valid_region]
    alive=a[:,None]>steps
    live=b[:,None]>steps
    assert not (force*(~live)).any()
    def cost(mask):
        return .01*(force*(~alive)*mask[:,None]).double().sum((1,2))
    x=(y["x"][:,5:,:m.bound]-ref["x"][:,25:,:m.bound]).norm(dim=-1)
    hard=(alive&~live).sum((1,2))/64.
    support=(discount*alive).double().sum((1,2))/64.
    results=dict(tp=(matched&(distance<=4)).sum(1),same=matched.sum(1),truth=true.sum(1),
                 pred=(valid&pred).sum(1),premature=(true&(b<=96)).sum(1),excluded=(~valid&pred).sum(1),
                 time_error=(distance*matched).sum(1),offset=((b-a)*matched).sum(1),
                 initial=cost(a==0),earlier=cost((a>0)&(a<=96)),dynamic=cost(a>96),
                 support=support,hard=hard,position=x.mean((1,2)),last=x[:,-1].mean(1),
                 gap_fp=((b==0)&(a>0)).sum(1),gap_fn=((b>0)&(a==0)).sum(1),
                 impulse=(y["impulse"]-ref["impulse"]).abs(),
                 momentum=y["charge"][:,0],spin=y["charge"][:,1],kinetic=y["charge"][:,2],
                 live_lost=(((b>0)&(b<=80))&((a==0)|(a>80))).sum(1),
                 live_missed=(((a>0)&(a<=80))&((b==0)|(b>80))).sum(1))
    results["leakage"]=results["initial"]+results["earlier"]+results["dynamic"]
    return results


def events(m,outputs,ref):
    mask=m.b<m.bound
    truth=ref["first"][:,mask]
    observed=(truth>96)&(truth<=160)
    guess=torch.stack([y["first"][:,mask] for y in outputs],1)
    predict=(guess>96)&(guess<=160)
    valid=truth>96
    err=predict.float()-observed[:,None].float()
    # w^T G w is the sum of squared errors of the four-way event mixture.
    gram=lambda a:a@a.transpose(1,2)
    return dict(gram=gram(err*valid[:,None]),unfiltered=gram(err),
                valid=valid.sum(1),total=torch.full_like(valid.sum(1),truth.size(1)),
                future_disagree=((predict.any(1)!=predict.all(1))&valid).sum(1))


def score(m,out,ref,hidden,model):
    results=[tally(m,y,ref) for y in out]
    weights=model["weights"]
    bank=model["bank"]
    d={k:torch.stack([z[k] for z in results],1) for k in results[0]}
    d.update(events(m,out[:4],ref))
    d.update(costs=model["costs"],mass=model["mass"],weights=weights)
    p=weights.new_tensor(PRIOR).expand_as(weights)
    loc=torch.stack([y["x"][:,5:,:m.bound] for y in out[:4]],1)
    for name,coeff in (("fixed",p),("optical",weights)):
        expected=(loc*coeff[:,:,None,None,None]).sum(1)
        d["mean_"+name]=(expected-ref["x"][:,25:,:m.bound]).norm(dim=-1).mean((1,2))
    fields=[s["z"] for s in bank]
    if model["intermediate"] is not None:
        fields.append(model["intermediate"])
    d["material_mse"]=torch.stack([(z["material"]-hidden["field"]).square().mean(1) for z in fields],1)
    d["gap_brier"]=torch.stack([(z["prob"]-hidden["gap"].float()).square().mean(1) for z in fields],1)
    d["gap_count"]=torch.stack([(z["absent"]!=hidden["gap"]).sum(1) for z in fields],1)
    z1=bank[1]
    region=m.b<m.bound
    first=torch.stack([s["state"]["first"][:,region] for s in bank],1)
    d["graph_from_center"]=((first>80)!=(first[:,1:2]>80)).sum(2)
    d["dynamic_from_center"]=(((first>0)&(first<=80))!=((first[:,1:2]>0)&(first[:,1:2]<=80))).sum(2)
    d["physical_from_center"]=torch.stack([((s["state"]["x"]!=z1["state"]["x"]).flatten(1).any(1)
            |(s["z"]["material"]!=z1["z"]["material"]).any(1)
            |(s["state"]["live"]!=z1["state"]["live"]).any(1)) for s in bank],1)
    assert all(v.isfinite().all() for v in d.values())
    return {k:numpy(v) for k,v in d.items()}


def proceed(app,m,p,model,action="free"):
    """Return all physical continuations, then a protection ablation for H0."""
    bank=model["bank"]
    out=[future(app,m,p,s,False,action) for s in bank]
    out.append(future(app,m,p,bank[0],True,action))
    report=dict(residual=max(float(y["residual"].max()) for y in out),
                budget_excess=max(float((y["budget"][...,0]-y["budget"][...,1]).max()) for y in out),
                violations=sum(int(y["violations"].sum()) for y in out),branches=len(out))
    return out,report
