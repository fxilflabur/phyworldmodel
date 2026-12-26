"""A physical forecast with one optional, prefix-only material decision override."""
import torch
import core32 as C
from regions32 import frame_observation,program
from heads32 import init_static,local_support,dynamic,hazard_input,convert
from engine32 import initial_peak,init_history,basis
from rollx import integrate,Audit,verified
from belief import infer


@torch.no_grad()
def hybrid(m,models,prefix,drive,origin,policy,beta,*,use_estimate=True,stop=256):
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
    start_support=local_support(m,initial)
    frame=origin//4
    d0=prefix["damage"][:,-1].float()
    damage=d0.clone()
    if use_estimate:
        belief=infer(m,prefix,origin)
        override=belief.measured
        crit=belief.mid
    oldx=list(prefix["x"][:,-5:].unbind(1))
    oldd=list(prefix["damage"][:,-5:].float().unbind(1))
    olda=[first>i*4 for i in range(frame-4,frame+1)]
    history=init_history(m,net,c,prefix,frame)
    pos=x.new_empty(len(x),stop-origin+1,C.N,2)
    vel=torch.empty_like(pos)
    pos[:,0],vel[:,0]=x,v
    integrated=x.new_zeros(len(x),C.E)
    limit=-torch.log1p(-x.new_tensor(policy["threshold"]))/policy["scale"]
    weights=x.new_tensor(beta)
    audit=Audit(initial)
    for j in range(stop-origin):
        k=origin+j
        physical=first>k
        st,unit=m.geometry(x)
        if k%4==0:
            if j:
                oldx=oldx[-4:]+[x]
                oldd=oldd[-4:]+[torch.where(physical,d0,1.)]
                olda=olda[-4:]+[physical]
            obs=frame_observation(m,c,[oldx[q] for q in (-1,-2,-3,0)],
                                  [oldd[q] for q in (-1,-2,0)],physical,k//4,olda[0],olda[-2],st)
            z,_=history.append(obs,k//4)
            ctx=hazard.context(m,z)
        support=local_support(m,physical)
        dyn=dynamic(m,c,x,v,k,st,unit,support)
        estimate=elastic(m,z,base,dyn)
        stiff=(estimate+(basis(m,estimate,support,start_support)*weights).sum(-1)).clamp(1.,3.)
        x,v=integrate(m,x,v,st,unit,k,stiff,physical,drive,c,audit)
        raw=hazard.read(ctx,base,dyn,hazard_input(dyn,st,peak))
        dh,inc=convert(raw,st,peak)
        integrated=integrated+dh*initial
        peak=torch.maximum(peak,st)
        proposed=(integrated>=limit)|(damage+inc>=1.)
        if use_estimate:
            inc=torch.where(override,(st-.55*crit).clamp_min(0.)*.075,inc)
            proposed=torch.where(override,(st>crit)|(damage+inc>=1.),proposed)
        first=torch.where(physical&proposed,k+1,first)
        damage=torch.where(first<=k+1,1.,(damage+inc).clamp_max(1.))
        pos[:,j+1],vel[:,j+1]=x,v
    finite=torch.isfinite(pos).all()&torch.isfinite(vel).all()&torch.isfinite(damage).all()&torch.isfinite(integrated).all()
    return verified(dict(x=pos,v=vel,first=first,cum=None,residual=audit.peak,violations=audit.bad,finite=finite))
