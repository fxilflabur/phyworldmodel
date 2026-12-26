"""Exact matched-state forks and a fixed per-substep compute budget."""
from copy import copy
import torch
from torch import nn
import core32 as C
from regions32 import frame_observation,program
from heads32 import init_static,local_support,dynamic,hazard_input,convert
from engine32 import initial_peak,init_history,basis
from rollx import integrate,Audit,verified

AT=76
STEPS=180
WINDOW=16
FORKS=11
PATHS=("record","A0","risk64","risk256","risk756","risk3026","gain256","reverse256",
       "strain256","random256","F0","Acal","Fcal")
QUOTAS={"risk64":64,"risk256":256,"risk756":756,"risk3026":3026,"gain256":256,
        "reverse256":256,"strain256":256,"random256":256}


class Benefit(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer("avg",torch.zeros(width))
        self.register_buffer("std",torch.ones(width))
        self.net=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,x):
        normalized=((x-self.avg)/self.std).clamp(-10.,10.)
        return self.net(normalized).squeeze(-1)


def scale_scores(scores,reverse=False):
    stable=scores-scores.mean(1,keepdim=True)
    std=(stable.square().mean(1,keepdim=True)+1.e-8).sqrt()
    return ((-1. if reverse else 1.)*stable/std).clamp(-1.5,1.5).exp()


class World:
    """State tensors are replaced, never modified in place. Forks own their history cursor."""
    def __init__(self,m,models,prefix,drive,policy,beta):
        assert set(prefix)=={"x","damage","first"} and set(drive)=={"axis","rate","ramp","A"}
        assert prefix["x"].size(1)==prefix["damage"].size(1)==20
        assert not ((prefix["first"]>AT)&(prefix["first"]!=257)).any()
        self.m=m
        self.net,self.elastic,self.hazard,self.refiner=models
        self.drive=drive
        self.c=program(m,drive)
        self.base,self.initial,_,self.v=init_static(m,self.c,prefix,AT)
        self.x=prefix["x"][:,-1].contiguous()
        self.peak=initial_peak(m,prefix,self.v)
        self.first=prefix["first"].clone()
        self.support=local_support(m,self.initial)
        self.d0=prefix["damage"][:,-1].float()
        self.damage=self.d0.clone()
        self.cum=self.x.new_zeros(len(self.x),C.E)
        self.oldx=list(prefix["x"][:,-5:].unbind(1))
        self.oldd=list(prefix["damage"][:,-5:].float().unbind(1))
        self.olda=[self.first>i*4 for i in range(15,20)]
        self.hist=init_history(m,self.net,self.c,prefix,19)
        self.limit=-torch.log1p(-self.x.new_tensor(policy["threshold"]))/policy["scale"]
        self.beta=self.x.new_tensor(beta)
        self.k=AT
        self.audit=Audit(self.initial)
        self.reads=torch.zeros((),device=m.device,dtype=torch.long)
        self.eligible=torch.zeros_like(self.reads)
        self.routes=0
        self.multiplier=None

    def fork(self):
        child=copy(self)
        child.hist=copy(self.hist)
        child.hist.buffer=list(self.hist.buffer)
        child.audit=Audit(self.first>self.k)
        child.reads=torch.zeros_like(self.reads)
        child.eligible=torch.zeros_like(self.eligible)
        return child

    def evidence(self):
        """Regional state only. This method has no features derived from the reference future."""
        m=self.m
        x=self.x
        k=self.k
        st=m.geometry(x)[0]
        live=self.first>k
        a=live.float()
        pos=x-m.ref-self.c["axis"]*self.c["scale"][:,k,None,None]
        v=self.v
        motion=torch.cat((pos,v,(pos.square().sum(-1,keepdim=True)),v.square().sum(-1,keepdim=True)),-1)
        motion=motion[:,m.block].mean(2)
        control=self.c["clock"][:,k//4,None,:].expand(-1,100,-1)
        exposed=(self.cum/self.limit).clamp(0.,1.)
        edges=torch.stack((a,self.initial.float(),st*a,st.abs()*a,st.square()*a,
                           self.peak*a,self.d0*a,self.damage*a,exposed*a,(exposed>.6)*a,
                           (st>.045)*a,(self.d0>0)*a,(st-self.peak)*a,self.base[:,:,6]*a),-1)
        summed=edges.new_zeros(len(x),100,edges.size(2)).index_add_(1,m.owner,edges)
        count=summed[:,:,:1].clamp_min(1.)
        maxima=torch.stack((st*a,exposed*a,self.damage*a,self.peak*a),-1)
        hi=maxima.new_zeros(len(x),100,4)
        hi.scatter_reduce_(1,m.owner[None,:,None].expand_as(maxima),maxima,"amax",include_self=True)
        return torch.cat((motion,control,summed[:,:,:2],summed[:,:,2:]/count,hi),-1)

    def route(self,context,model,reverse=False):
        self.multiplier=scale_scores(model(context),reverse)[:,self.m.owner]
        self.routes+=1

    def advance(self,n,kind,capture=None,fixed=None):
        assert kind in PATHS and self.k%4==0 and self.k+n<=256
        m=self.m
        quota=QUOTAS.get(kind,0)
        for _ in range(n):
            k=self.k
            live=self.initial if kind=="record" else self.first>k
            x,v=self.x,self.v
            st,unit=m.geometry(x)
            if k%4==0:
                if k>AT:
                    self.oldx=self.oldx[-4:]+[x]
                    self.oldd=self.oldd[-4:]+[torch.where(live,self.d0,1.)]
                    self.olda=self.olda[-4:]+[live]
                obs=frame_observation(m,self.c,[self.oldx[q] for q in (-1,-2,-3,0)],
                                      [self.oldd[q] for q in (-1,-2,0)],live,k//4,self.olda[0],self.olda[-2],st)
                z,_=self.hist.append(obs,k//4)
                ctx=self.hazard.context(m,z)
            support=local_support(m,live)
            dyn=dynamic(m,self.c,x,v,k,st,unit,support)
            estimate=self.elastic(m,z,self.base,dyn)
            stiff=(estimate+(basis(m,estimate,support,self.support)*self.beta).sum(-1)).clamp(1.,3.)
            self.x,self.v=integrate(m,x,v,st,unit,k,stiff,live,self.drive,self.c,self.audit)
            extra=hazard_input(dyn,st,self.peak)
            raw=self.hazard.read(ctx,self.base,dyn,extra)
            if quota:
                if kind=="random256":
                    rank=fixed
                elif kind=="strain256":
                    rank=st
                else:
                    dh,_=convert(raw,st,self.peak)
                    rank=dh+1.e-5*st.clamp(-1.,1.)
                    if kind in ("gain256","reverse256"):
                        rank=rank*self.multiplier
                idx=rank.masked_fill(~live,-100.).topk(quota,dim=1,sorted=False).indices
                self.reads+=live.gather(1,idx).sum()
                self.eligible+=live.sum()
                update=self.refiner(m,z,self.base,dyn,extra,raw,live,idx)
                raw.scatter_(1,idx[...,None].expand(-1,-1,2),update)
            dh,inc=convert(raw,st,self.peak)
            self.cum=self.cum+dh*self.initial
            self.peak=torch.maximum(self.peak,st)
            fresh=(self.first>k)&((self.cum>=self.limit)|(self.damage+inc>=1.))
            self.first=torch.where(fresh,k+1,self.first)
            self.damage=torch.where(self.first<=k+1,1.,(self.damage+inc).clamp_max(1.))
            self.k=k+1
            if capture is not None:
                j=self.k-AT
                capture["x"][:,j],capture["v"][:,j],capture["cum"][:,j]=self.x,self.v,self.cum

    def valid(self):
        return torch.isfinite(self.x).all()&torch.isfinite(self.v).all()&torch.isfinite(self.cum).all()&torch.isfinite(self.damage).all()


@torch.no_grad()
def run(m,models,view,policy,beta,kind,router=None,rng=0,stop=256):
    assert AT<stop<=256 and stop%4==0
    state=World(m,models,*view,policy,beta)
    x=state.x
    pos=x.new_empty(len(x),stop-AT+1,C.N,2)
    capture=dict(x=pos,v=torch.empty_like(pos),cum=x.new_zeros(len(x),stop-AT+1,C.E))
    pos[:,0],capture["v"][:,0]=x,state.v
    fixed=None
    if kind=="random256":
        fixed=torch.rand((len(x),C.E),device=m.device,generator=torch.Generator(device=m.device).manual_seed(rng))
    while state.k<stop:
        if kind in ("gain256","reverse256") and state.routes<FORKS:
            state.route(state.evidence(),router,kind=="reverse256")
        state.advance(min(stop-state.k,WINDOW),kind,capture,fixed)
    return verified(dict(**capture,first=state.first,residual=state.audit.peak,violations=state.audit.bad,
                         reads=state.reads,eligible=state.eligible,routes=state.routes,finite=state.valid()&
                         torch.isfinite(pos).all()&torch.isfinite(capture["v"]).all()&torch.isfinite(capture["cum"]).all()))


@torch.no_grad()
def branches(m,models,view,policy,beta):
    """Generate causal pairs. This function has no trajectory labels, even during training."""
    state=World(m,models,*view,policy,beta)
    inputs=[]
    predictions=[]
    violations=[]
    residual=[]
    finite=[]
    for j in range(FORKS):
        inputs.append(state.evidence())
        alternative=state.fork()
        state.advance(WINDOW,"A0")
        alternative.advance(WINDOW,"risk3026")
        assert alternative.k==state.k
        predictions.append(torch.stack([state.x,alternative.x],1))
        violations.append(alternative.audit.bad)
        residual.append(alternative.audit.peak)
        finite.append(alternative.valid())
    assert state.k==252
    state.advance(4,"A0")
    assert torch.stack(finite).all() and state.valid()
    assert not torch.stack(violations+[state.audit.bad]).any()
    balance=torch.stack(residual+[state.audit.peak]).amax(0)
    assert float(balance.max())<=32*torch.finfo(torch.float32).eps
    return torch.stack(inputs,1),torch.stack(predictions,1),state,balance


def targets(m,predicted,positions):
    # Only this scorer sees the reference. Normalizing by equal per-window budgets
    # cannot change the ordering of local reductions.
    at=torch.arange(AT+WINDOW,253,WINDOW,device=m.device)
    err=(predicted-positions[:,at,None]).norm(dim=-1)
    delta=err[:,:,0]-err[:,:,1]
    return delta[:,:,m.block].mean(-1)
