"""No future data reaches the predictor. Metrics are computed only after its state is returned."""
import torch
import numpy as np
from metrics7 import COLS,score as score2
from confidence8 import COLUMNS,evaluate
from quality9 import readings
from volume13 import DATES,STEPS
from bodies10 import DT


def pack(**values):
    n=len(next(iter(values.values())))
    assert all(v.shape==(n,) for v in values.values())
    matrix=torch.stack([v.double() for v in values.values()],1)
    if not torch.isfinite(matrix).all():
        raise ValueError("Nonfinite outcomes")
    return matrix.cpu().numpy(),tuple(values)


def columns(x,names):
    return {k:x[...,j] for j,k in enumerate(names)}


def frozen2(y,d):
    m=score2(y,d)
    return columns(m,COLS)


def score11(y,d):
    raw=columns(evaluate(y,d),COLUMNS)
    subset=("pos","vel","window","kin_abs","tp","fp","fn","early_survivor","all_fp",
            "lost48","leak48","drag48","lost255","leak255","drag255","post48","pos4","pos8",
            "external","drag","measured_k","release","constitutive","numerical","closure","kin_closure")
    labels={k:torch.from_numpy(raw[k]).to(y["x"].device) for k in subset}
    old=d["first"]
    force=y["support"][255][1]
    before=(old>128)&(old<=192)
    later=(old>192)&(old<=255)
    delta=y.get("dynamic",force.new_zeros(len(force),1,4))[:,-1]
    labels.update(earlier=(force*before).sum(1),later=(force*later).sum(1),
                  change_k=delta[:,2],change_c=delta[:,3])
    return pack(**labels)


def score12(y,d,mask,mode):
    raw=frozen2(y,d)
    data=readings(d,y,mask,mode).sum(1)
    v=torch.as_tensor(data,device=y["x"].device)
    keys="pos vel window kin_abs tp fp fn early_survivor all_fp post48 pos4 pos8".split()
    selected=torch.stack([p.seen for p in y["measurements"]],1)
    confidence=y.get("confidence")
    gain=selected.sum((1,2)).float() if confidence is None else (confidence[...,1]*selected).sum((1,2))
    count=selected.sum((1,2))
    return pack(**{k:raw[k] for k in keys},accepted=v[:,0],eligible=v[:,1],correct=v[:,2],
               wrong=v[:,3],error_sum=v[:,4],square_sum=v[:,5],prev_sum=v[:,6],gain_sum=gain,count=count)


def score3(y,ref):
    diff=(y["x"]-ref["x"]).norm(dim=-1).mean(-1)
    vd=(y["v"]-ref["v"]).norm(dim=-1).mean(-1)
    first,actual=y["first"],ref["first"]
    truth=(actual>0)&(actual<=STEPS)
    pred=(first>0)&(first<=STEPS)
    tp=pred&truth
    future=actual>96
    post=(first>96)&pred&future
    after=truth&future
    dyaw=y["energy"][:,-1]-ref["energy"][:,-1]
    key=ref["energy"][:,0].clamp_min(.1)
    hit=y["hit"]<=STEPS
    h0=ref["hit"]<=STEPS
    return dict(pos=diff[:,-1],vel=vd[:,-1],window=diff[:,25:].mean(1),vwin=vd[:,25:].mean(1),
                stop=diff[:,24],motion=diff[:,8],recovery=diff[:,14],mid=diff[:,32],kin_abs=dyaw.abs()/key,
                tp=tp.sum(1),fp=(pred&~truth).sum(1),fn=(~pred&truth).sum(1),
                ft=(after&post).sum(1),ff=(post&~after).sum(1),fm=(after&~post).sum(1),
                early=((first>0)&(first<=96)&future).sum(1),true_events=truth.sum(1),events=pred.sum(1),
                overlap=y["overlap"],hit=hit,contact_error=(h0!=hit),onset=(y["hit"]-ref["hit"]).abs()*DT,
                impulse=y["impulse"],j_err=(y["impulse"]-ref["impulse"]).abs(),
                correction=y["correction"]/key,force_work=y["work"]/key)


def score13(y,ref):
    metrics=score3(y,ref)
    z=y["jumps"]
    metric=z[...,2].sum(1)
    angular=z[...,3].sum(1)
    obs=y["x"].new_zeros(len(z))
    if "seen" in y:
        obs=y["seen"].sum((2,3)).mean(1)
    return pack(**metrics,dp=metric,dl=angular,accepted=obs)


def score14(y,truth,prob,label):
    # Each family has the four ground truths exactly once. No truth index enters the net.
    k=prob.argmax(-1)
    mat=(prob[:,2]+prob[:,3])
    seam=(prob[:,1]+prob[:,3])
    a,b=label//2,label%2
    v=score3(y,truth)
    prior=(y["first"]==0)
    actual=(truth["first"]==0)
    exact=prior==actual
    return pack(**v,material=(mat-a).square(),link=(seam-b).square(),material_acc=((mat>=.5)==a),
                link_acc=((seam>=.5)==b),joint=(k==label),nll=-prob.gather(1,label[:,None])[:,0].clamp_min(1e-9).log(),
                surprise=(prob-.25).abs().amax(1),entropy=-(prob*prob.clamp_min(1e-9).log()).sum(1),
                missing_mismatch=(~exact).sum(1),wrong_support=(~prior&actual).sum(1))


def f1(tp,fp,fn):
    return 2*tp/max(1e-12,2*tp+fp+fn)


def cost(values,cols):
    v=dict(zip(cols,values.mean(0).tolist()))
    return {**{k:v[k] for k in ("pos","vel","early_survivor","drag255","lost255","kin_abs","onset","j_err") if k in v},
            "f1":f1(v["tp"],v["fp"],v["fn"])}
