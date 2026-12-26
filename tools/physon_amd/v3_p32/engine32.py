"""Substep dynamics under an explicit record-only / commit switch.
The forecasting routine has no reference trajectory or material labels in its public input.
"""
from dataclasses import dataclass
import torch

import core32 as C
from regions32 import History,frame_observation,program
from heads32 import init_static,local_support,dynamic,hazard_input,convert,key_subset
from audit32 import residuals


MIXED=True


@dataclass(frozen=True)
class Mode:
    commit: bool
    refresh: bool=True
    refine: bool=False
    exact: bool=False


def prior_obs(m,c,obs,f):
    ids=[f,f-1,f-2,f-4]
    xs=[obs["x"][:,j] for j in ids]
    ds=[obs["damage"][:,j].float() for j in (f,f-1,f-4)]
    a=[obs["first"]>4*j for j in (f,f-1,f-4)]
    return frame_observation(m,c,xs,ds,a[0],f,a[2],a[1])


def initial_peak(m,prefix,velocity):
    # Estimate the last pre-origin substep without seeing the next one.
    p=prefix["x"]
    s=m.geometry(p[:,-1]-C.DT*velocity)[0].clamp_min(0.)
    for v in p[:,:-1].unbind(1):
        s=torch.maximum(s,m.geometry(v)[0])
    return s


def basis(m,k,support,start_support):
    # Only physics-side variables, never the proposed event ledger.
    removed=(start_support-support).clamp_min(0.)
    u,v=removed[:,m.s],removed[:,m.d]
    return torch.stack((torch.ones_like(k),k-2.,(u+v).clamp_max(1.),(u-v).abs()),-1)


def user_inputs(d,origin,exact=False):
    from heads32 import observe,plan_view
    return observe(d,origin,exact),plan_view(d)


class Ridge:
    """A detached sufficient-statistics sink. Outputs can only be read after rollout."""
    def __init__(self,m,target):
        self.m=m
        self.target=target
        self.gram=torch.zeros(4,4,dtype=torch.float64,device=m.device)
        self.rhs=torch.zeros(4,dtype=torch.float64,device=m.device)
        self.count=0

    def add(self,j,inputs,unit,st,active,force):
        m=self.m
        pair=(unit*st[...,None])*active[...,None]
        x=inputs[...,None]*pair[:,:,None,:]
        a=inputs.new_zeros(len(x),C.N,4,2)
        a.index_add_(1,m.s,x)
        a.index_add_(1,m.d,-x)
        a=a.transpose(2,3).reshape(-1,4).double()
        diff=(self.target[:,j]-force).flatten().double()
        self.gram+=a.T@a
        self.rhs+=a.T@diff
        self.count+=a.shape[0]

    def solution(self):
        reg=self.gram.diag().clamp_min(1.)*.05+.0001
        weights=torch.linalg.solve(self.gram+reg.diag(),self.rhs)
        bounds=weights.new_tensor([.12,.25,.25,.25])
        return weights.clamp(-bounds,bounds).float()


def init_history(m,net,c,obs,frame):
    hist=History(m,net,frame)
    if net.kind!="R":
        for f in range(frame-15,frame):
            hist.append(prior_obs(m,c,obs,f),f,False)
    return hist


@torch.no_grad()
def forecast(m,models,prefix,drive,origin,mode,*,scale=1.,threshold=.55,beta=None,
             stop=256,collector=None,debug=False,oracle_steps=None,check_every=True):
    """oracle_steps is exclusively the development-only diagnostic. Never accept it when scoring."""
    assert origin in (C.EARLY,C.LATE) and origin<stop<=C.TMAX
    assert set(prefix)==({"x","damage","first","v_now"} if mode.exact else {"x","damage","first"})
    assert set(drive)=={"axis","rate","ramp","A"}
    assert prefix["x"].size(1)==origin//4+1
    assert not ((prefix["first"]>origin)&(prefix["first"]!=257)).any()
    if oracle_steps is not None:
        assert mode.commit and not (C.RECORDS/"lock.json").exists()
    if collector is not None:
        assert beta is None and not (C.RECORDS/"lock.json").exists()
    net,elastic,hazard,qkv=models
    controls=program(m,drive)
    base,initial,_,v=init_static(m,controls,prefix,origin)
    if mode.exact:
        v=prefix["v_now"]
    x=prefix["x"][:,-1].contiguous()
    peak=initial_peak(m,prefix,v)
    first=prefix["first"].clone()
    active=initial
    start_support=local_support(m,initial)
    b=len(x)
    frame=origin//4
    d0=prefix["damage"][:,-1].float()
    d_event=d0.clone()
    oldx=list(prefix["x"][:,-5:].unbind(1))
    oldd=list(prefix["damage"][:,-5:].float().unbind(1))
    olda=[first>k*4 for k in range(frame-4,frame+1)]
    history=init_history(m,net,controls,prefix,frame)
    n=stop-origin
    trajectory=x.new_empty(b,n+1,C.N,2)
    velocity=torch.empty_like(trajectory)
    trajectory[:,0]=x
    velocity[:,0]=v
    cum=x.new_zeros(b,n+1,C.E)
    integrated=cum[:,0]
    maxres=x.new_zeros(3)
    violations=torch.zeros(5,dtype=torch.long,device=x.device)
    velocity_floor=x.new_tensor(0.)
    limit=-torch.log1p(-torch.as_tensor(threshold,device=x.device,dtype=torch.float32))/scale
    weights=x.new_zeros(4) if beta is None else torch.as_tensor(beta,dtype=torch.float32,device=x.device)
    contexts=[]
    key_reads=torch.zeros((),device=x.device,dtype=torch.long)
    logging=[]
    last_phys=initial
    for step in range(n):
        k=origin+step
        # Only this mask and its causal consequences can convey an event to mechanics.
        if mode.commit:
            physical=first>k if oracle_steps is None else oracle_steps>k
        else:
            physical=initial
        st,unit=m.geometry(x)
        if k%4==0:
            if step:
                oldx=oldx[-4:]+[x]
                # No direct prefracture softening in P0. Keep the original continuous
                # damage evidence until failure; ledger increments only inform decisions.
                oldd=oldd[-4:]+[torch.where(physical,d0,1.)]
                olda=olda[-4:]+[physical]
            obs=frame_observation(m,controls,[oldx[j] for j in (-1,-2,-3,0)],
                                  [oldd[j] for j in (-1,-2,0)],physical,k//4,olda[0],olda[-2],st)
            z,nt=history.append(obs,k//4)
            contexts.append(nt)
            with torch.amp.autocast("cuda",dtype=torch.bfloat16,enabled=x.is_cuda and MIXED):
                event_context=hazard.context(m,z)
        # Frame-only contrast leaves the feature stale, never the actual force mask.
        if k%4==0 or (mode.refresh and mode.commit):
            support=local_support(m,physical)
        dyn=dynamic(m,controls,x,v,k,st,unit,support)
        extra=hazard_input(dyn,st,peak)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16,enabled=x.is_cuda and MIXED):
            estimate=elastic(m,z,base,dyn)
            raw=hazard.read(event_context,base,dyn,extra)
            if mode.refine:
                ledger_active=first>k
                keys=key_subset(raw,st,peak,ledger_active)
                key_reads+=ledger_active.gather(1,keys).sum()
                update=qkv(m,z,base,dyn,extra,raw,ledger_active,keys)
                raw.scatter_(1,keys[...,None].expand(-1,-1,2),update)
        inp=basis(m,estimate,support,start_support)
        stiff=(estimate+(inp*weights).sum(-1)).clamp(1.,3.)
        pair=(st*stiff*physical)[...,None]*unit
        force=m.scatter(pair)
        if collector is not None:
            collector.add(k,inp,unit,st,physical,force)
        goal=m.ref+drive["axis"]*controls["eps"][:,k+1,None,None]
        ext=4*(goal-x)-.6*v
        nxt=(v+C.DT*(force+ext))*(1-.35*C.DT)
        if check_every:
            maxres=torch.maximum(maxres,residuals(x,v,force,ext,nxt).amax(0))
            violations[0]+=((~physical)&pair.ne(0).any(-1)).sum()
            violations[1]+=(~last_phys&physical).sum()
            violations[2]+=((physical!=(first>k)) if mode.commit and oracle_steps is None else (physical!=initial) if not mode.commit else torch.zeros_like(physical)).sum()
        if debug:
            logging.append((force.clone(),physical.clone(),z.clone(),support.clone()))
        # The substep starts with the old support. Its new event is visible only at k+1.
        dh,inc=convert(raw,st,peak)
        integrated=integrated+dh*initial
        peak=torch.maximum(peak,st)
        next_d=(d_event+inc).clamp_max(1.)
        fresh=(first>k)&((integrated>=limit)|(next_d>=1.))
        first=torch.where(fresh,k+1,first)
        dnext=torch.where(first<=k+1,1.,next_d)
        if check_every:
            violations[3]+=(dnext<d_event).sum()
            violations[4]+=((first<=k+1)&(dnext!=1.)).sum()
        d_event=dnext
        x=x+C.DT*nxt
        v=nxt
        last_phys=physical
        trajectory[:,step+1]=x
        velocity[:,step+1]=v
        cum[:,step+1]=integrated
    finite=(torch.isfinite(trajectory).all()&torch.isfinite(velocity).all()&torch.isfinite(cum).all()
            &torch.isfinite(maxres).all()&torch.isfinite(d_event).all())
    return dict(x=trajectory,v=velocity,first=first,cum=cum,residual=maxres,violations=violations,finite=finite,
                count=contexts,active_refinements=key_reads,debug=logging)
