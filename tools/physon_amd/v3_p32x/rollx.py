"""Closed-loop diagnostic forward and frozen event-table counterfactuals.

The default mode has exactly the inputs of engine32.forecast. No labels are
accepted by the deployable entry point. Privileged substitutions live below it.
"""
from dataclasses import dataclass
import torch

import core32 as C
from regions32 import frame_observation, program
from heads32 import init_static,local_support,dynamic,hazard_input,convert
from engine32 import initial_peak,init_history,basis
from audit32 import residuals


@dataclass(frozen=True)
class Intervention:
    table: torch.Tensor=None
    stiffness: torch.Tensor=None
    critical: torch.Tensor=None
    exact_velocity: torch.Tensor=None


def schedules(predicted,answer,at=C.EARLY):
    """Bits 1,2,4 remove false positives, fill missed events, fix hit times."""
    assert predicted.shape==answer.shape
    init=answer>at
    assert torch.equal(predicted<=at,answer<=at)
    assert torch.equal(predicted[~init],answer[~init])
    p=init&(predicted<=256)
    t=init&(answer<=256)
    tp=p&t
    fp=p&~t
    fn=t&~p
    times={}
    for bits in range(8):
        select=torch.zeros_like(t)
        if bits&1:
            select|=fp
        if bits&2:
            select|=fn
        if bits&4:
            select|=tp
        times[bits]=torch.where(select,answer,predicted)
    assert torch.equal(times[7],answer)
    ordered=torch.where(p,predicted,257).sort(dim=1).values
    median=ordered.gather(1,((p.sum(1,keepdim=True)-1)//2).clamp_min(0)).clamp_max(256)
    times[8]=torch.where(fn,median,times[1])
    assert torch.equal(times[8]<=256,answer<=256)
    return times


class Audit:
    def __init__(self,mask):
        self.last=mask
        self.peak=torch.zeros(3,device=mask.device)
        self.bad=torch.zeros(3,dtype=torch.long,device=mask.device)

    def track(self,x,v,force,ext,nxt,pair,live):
        self.peak=torch.maximum(self.peak,residuals(x,v,force,ext,nxt).amax(0))
        self.bad[0]+=((~live)&pair.ne(0).any(-1)).sum()
        self.bad[1]+=(~self.last&live).sum()
        self.bad[2]+=(~torch.isfinite(nxt)).sum()
        self.last=live


def verified(res):
    assert bool(res["finite"]) and not bool(res["violations"].any())
    assert float(res["residual"].max())<=32*torch.finfo(torch.float32).eps
    return res


def integrate(m,x,v,st,unit,k,stiff,physical,drive,c,audit):
    pair=(st*stiff*physical)[...,None]*unit
    force=m.scatter(pair)
    goal=m.ref+drive["axis"]*c["eps"][:,k+1,None,None]
    ext=4*(goal-x)-.6*v
    nxt=(v+C.DT*(force+ext))*(1-.35*C.DT)
    audit.track(x,v,force,ext,nxt,pair,physical)
    return x+C.DT*nxt,nxt


def apply_law(first,damage,st,crit,k):
    # The update uses start-of-substep geometry and takes effect at its end.
    new_damage=(damage+(st-.55*crit).clamp_min(0.)*(2.5*C.DT)).clamp_max(1.)
    fresh=(first>k)&((st>crit)|(new_damage>=1.))
    first=torch.where(fresh,k+1,first)
    return first,torch.where(first<=k+1,1.,new_damage)


@torch.no_grad()
def _roll(m,models,prefix,drive,origin,policy,beta,carry,intervention,stop):
    assert set(prefix)=={"x","damage","first"} and set(drive)=={"axis","rate","ramp","A"}
    assert prefix["x"].size(1)==prefix["damage"].size(1)==origin//4+1
    assert not ((prefix["first"]>origin)&(prefix["first"]!=257)).any()
    assert origin in (C.EARLY,C.LATE) and origin<stop<=256
    net,elastic,hazard,_=models
    c=program(m,drive)
    base,initial,_,v=init_static(m,c,prefix,origin)
    x=prefix["x"][:,-1].contiguous()
    peak=initial_peak(m,prefix,v)
    first=prefix["first"].clone()
    if intervention.table is not None:
        assert torch.equal(intervention.table>origin,initial)
        assert not carry and intervention.critical is None
        first=intervention.table.clone()
    start_support=local_support(m,initial)
    frame=origin//4
    d0=prefix["damage"][:,-1].float()
    damage=d0.clone()
    oldx=list(prefix["x"][:,-5:].unbind(1))
    oldd=list(prefix["damage"][:,-5:].float().unbind(1))
    olda=[prefix["first"]>i*4 for i in range(frame-4,frame+1)]
    history=init_history(m,net,c,prefix,frame)
    b=len(x)
    n=stop-origin
    pos=x.new_empty(b,n+1,C.N,2)
    vel=torch.empty_like(pos)
    pos[:,0],vel[:,0]=x,v
    learned=intervention.table is None and intervention.critical is None
    cum=x.new_zeros(b,n+1,C.E) if learned else None
    integrated=x.new_zeros(b,C.E)
    limit=-torch.log1p(-x.new_tensor(policy["threshold"]))/policy["scale"]
    weights=x.new_tensor(beta)
    audit=Audit(initial)
    for step in range(n):
        k=origin+step
        physical=first>k
        st,unit=m.geometry(x)
        if k%4==0:
            if step:
                oldx=oldx[-4:]+[x]
                oldd=oldd[-4:]+[torch.where(physical,damage if carry else d0,1.)]
                olda=olda[-4:]+[physical]
            obs=frame_observation(m,c,[oldx[j] for j in (-1,-2,-3,0)],
                                  [oldd[j] for j in (-1,-2,0)],physical,k//4,olda[0],olda[-2],st)
            z,_=history.append(obs,k//4)
            if learned:
                ctx=hazard.context(m,z)
        support=local_support(m,physical)
        dyn=dynamic(m,c,x,v,k,st,unit,support)
        if intervention.stiffness is None:
            estimate=elastic(m,z,base,dyn)
            inp=basis(m,estimate,support,start_support)
            stiff=(estimate+(inp*weights).sum(-1)).clamp(1.,3.)
        else:
            stiff=intervention.stiffness
        x,v=integrate(m,x,v,st,unit,k,stiff,physical,drive,c,audit)
        if learned:
            raw=hazard.read(ctx,base,dyn,hazard_input(dyn,st,peak))
            dh,inc=convert(raw,st,peak)
            integrated=integrated+dh*initial
            peak=torch.maximum(peak,st)
            next_d=(damage+inc).clamp_max(1.)
            fresh=(first>k)&((integrated>=limit)|(next_d>=1.))
            first=torch.where(fresh,k+1,first)
            damage=torch.where(first<=k+1,1.,next_d)
            cum[:,step+1]=integrated
        elif intervention.critical is not None:
            first,damage=apply_law(first,damage,st,intervention.critical,k)
        pos[:,step+1],vel[:,step+1]=x,v
    finite=torch.isfinite(pos).all()&torch.isfinite(vel).all()&torch.isfinite(damage).all()
    if learned:
        finite&=torch.isfinite(cum).all()
    return verified(dict(x=pos,v=vel,first=first,cum=cum,residual=audit.peak,violations=audit.bad,finite=finite))


def propagate_damage(m,models,prefix,drive,origin,policy,beta,stop=256):
    """No true material, event timetable, or reference-state input."""
    return _roll(m,models,prefix,drive,origin,policy,beta,True,Intervention(),stop)


def counterfactual(m,models,prefix,drive,origin,policy,beta,privileged,stop=256):
    assert type(privileged) is Intervention and privileged.exact_velocity is None
    assert sum(v is not None for v in (privileged.table,privileged.stiffness,privileged.critical))==1
    return _roll(m,models,prefix,drive,origin,policy,beta,False,privileged,stop)


@torch.no_grad()
def material_roll(m,prefix,drive,origin,stiff,crit,exact_v=None,stop=256):
    """Forward use of an explicit field. This code does not derive it from any target."""
    assert set(prefix)=={"x","damage","first"} and set(drive)=={"axis","rate","ramp","A"}
    assert prefix["x"].size(1)==prefix["damage"].size(1)==origin//4+1
    assert not ((prefix["first"]>origin)&(prefix["first"]!=257)).any()
    assert torch.isfinite(crit).all() and torch.isfinite(stiff).all() and (crit>0).all() and (stiff>0).all()
    c=program(m,drive)
    x=prefix["x"][:,-1].contiguous()
    v=(x-prefix["x"][:,-2])/.12 if exact_v is None else exact_v
    first=prefix["first"].clone()
    damage=prefix["damage"][:,-1].float()
    n=stop-origin
    pos=x.new_empty(len(x),n+1,C.N,2)
    vel=torch.empty_like(pos)
    pos[:,0],vel[:,0]=x,v
    audit=Audit(first>origin)
    for k in range(origin,stop):
        st,unit=m.geometry(x)
        x,v=integrate(m,x,v,st,unit,k,stiff,first>k,drive,c,audit)
        first,damage=apply_law(first,damage,st,crit,k)
        pos[:,k+1-origin],vel[:,k+1-origin]=x,v
    return verified(dict(x=pos,v=vel,first=first,cum=None,residual=audit.peak,violations=audit.bad,
                         finite=torch.isfinite(pos).all()&torch.isfinite(vel).all()&torch.isfinite(damage).all()))
