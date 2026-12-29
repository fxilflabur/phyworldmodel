"""Outcome-only scoring, grouped downstream by independent family and training seed."""
import torch
from env24 import numpy


def evaluate(m,y,t,p,z,q):
    pos=(y["x"][:,21:,:m.bound]-t["x"][:,21:,:m.bound]).norm(dim=-1)
    vel=(y["v"][:,21:,:m.bound]-t["v"][:,21:,:m.bound]).norm(dim=-1)
    b=m.b<m.bound
    real=t["first"][:,b]
    guess=y["first"][:,b]
    tr=(real>80)&(real<=160)
    pred=(guess>80)&(guess<=160)&(real>80)
    fitted=tr&pred
    a=z["prob"]
    ref=q["prob"]
    desc=(a-ref)@p["materials"]
    gaps=z["gaps"]
    true=q["absent"]
    selected=z["absent"]
    result=dict(location=pos.mean((1,2)),final=pos[:,-1].mean(1),speed=vel.mean((1,2)),
        impulse=(y["impulse"]-t["impulse"]).abs(),physical_mse=desc.square().mean((1,2)),
        hardness=desc[...,0].square().mean(1),toughness=desc[...,1].square().mean(1),
        mix=(a-ref).square().mean((1,2)),tv=.5*(a-ref).abs().sum(-1).mean(1),
        kld=(ref*((ref+1.e-7).log()-(a+1.e-7).log())).sum(-1).mean(1),
        ident=(a.argmax(-1)==ref.argmax(-1)).float().mean(1),entropy=-(a*(a+1.e-9).log()).sum(-1).mean(1),
        brier=(gaps-true.float()).square().mean(1),gap_pred=selected.sum(1),gap_true=true.sum(1),
        gap_match=(selected&true).sum(1),matched=fitted.sum(1),
        timed=(fitted&((guess-real).abs()<=4)).sum(1),actual=tr.sum(1),predicted=pred.sum(1),
        early=((guess<=80)&tr).sum(1),energy=(y["energy"][:,21:]-t["energy"][:,21:]).abs().mean(1))
    return {k:numpy(v) for k,v in result.items()}


def exposure(m,y,t):
    region=m.b<m.bound
    dt=torch.arange(160,device=m.device)[None,:,None]
    a=t["first"][:,region,None].transpose(1,2)
    b=y["first"][:,region,None].transpose(1,2)
    f=y["force"][:,:,region].norm(dim=-1)
    after=(dt>=80)
    wrong=(a<=dt)&after
    leak=lambda sel:.01*(wrong*sel*f).double().sum((1,2))
    return {k:numpy(v) for k,v in dict(old_leak=leak(a==0),early_leak=leak((a>0)&(a<=80)),late_leak=leak(a>80),
        total_leak=leak(torch.ones_like(wrong)),support=((b<=dt)&(a>dt)&after).double().sum((1,2))/80.).items()}


def differences(m,p,old,z,w,perm,y,r):
    from world24 import move_mass
    def err(a,b):
        return numpy((a-b).abs().flatten(1).amax(1))
    d=dict(prob_delta=err(move_mass(z["prob"],perm),w["prob"]),gap_delta=err(z["gaps"],w["gaps"]),
           assignment=numpy((z["absent"]!=w["absent"]).sum(1)),
           x_delta=err(y["x"],r["x"]),v_delta=err(y["v"],r["v"]),
           force_delta=err(y["force"],r["force"]),energy_delta=err(y["energy"],r["energy"]),
           hit_delta=numpy((y["impulse"]-r["impulse"]).abs()),
           broken_delta=numpy((y["first"]!=r["first"]).sum(1)))
    return d
