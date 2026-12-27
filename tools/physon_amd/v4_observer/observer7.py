"""A masked measurement interface and two Transformer observers. No simulator targets here."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from transformer4 import FragmentAttention,ParticleAttention,Residual
from physics4 import current

DATES=(36,40,44,48)
START=128
END=256
NODE=24
EDGE=26
WIDTH=16
BASE=(2.,.072,.32,.012,0.)


@dataclass(frozen=True)
class Packet:
    frame:int
    seen:torch.Tensor
    xy:torch.Tensor
    known:torch.Tensor
    broken:torch.Tensor

    def check(self,m,frame,b):
        if self.frame!=frame or frame not in DATES:
            raise ValueError("Unexpected or out-of-order observation")
        for x,n in ((self.seen,m.n),(self.known,m.e),(self.broken,m.e)):
            if x.dtype!=torch.bool or x.shape!=(b,n) or x.device!=m.ref.device:
                raise ValueError("Invalid observation mask")
        if self.xy.shape!=(b,m.n,2) or self.xy.dtype!=torch.float32 or self.xy.device!=m.ref.device:
            raise ValueError("Invalid measured positions")
        valid=self.seen[:,m.s]&self.seen[:,m.d]
        if ((self.known&~valid)|(self.broken&~self.known)).any() or not torch.isfinite(self.xy).all():
            raise ValueError("Non-finite or unobservable measurement")


def prior_view(d):
    # Only up to frame 32. The binary ledger provides no continuous damage evidence.
    x=d["x"][:,:33].clone().contiguous()
    first=torch.where(d["first"]<=START,d["first"],257)
    ticks=4*torch.arange(33,device=x.device)
    damage=(first[:,None]<=ticks[None,:,None]).half()
    return dict(x=x,damage=damage,first=first),{k:d[k].clone() for k in ("A","axis","ramp","rate")}


def measure(m,d,frame,links):
    """Sensor emulator. Only the requested frame and observed bits leave this boundary."""
    j=DATES.index(frame)
    seen=d["seen"][:,j].clone().contiguous()
    xy=torch.where(seen[...,None],d["x"][:,frame]+d["noise"][:,j],0.)
    known=(seen[:,m.s]&seen[:,m.d]&d["probe"][:,j]) if links else torch.zeros_like(d["probe"][:,j])
    broken=known&(d["first"]<=4*frame)
    return Packet(frame,seen,xy,known,broken)


def features(m,c,x,v,first,peak,hazard,packet,last,when):
    """Public information only. Endpoints enter symmetrically. No use of latent targets."""
    f=packet.frame
    seen=packet.seen
    known=packet.known
    failed=packet.broken
    live=first>4*f
    s,d=m.s,m.d
    observed=seen[...,None]
    error=torch.where(observed,packet.xy-x,0.)
    age=(f-when).float().clamp_min(1)
    avg=torch.where(observed,(packet.xy-last)/(.12*age[...,None]),v)
    stretch,u=m.geometry(x)
    node,edge=current(m,c,x,v,f*4,stretch,u,live,peak)
    totals=m.sum_to_nodes(torch.stack((known,failed,failed&live,known&~failed&~live),-1).float())
    counts=totals/m.degree[None,:,None]
    bias=m.scatter((2.*stretch*live)[...,None]*u)
    env=torch.cat((node,error*160.,(avg-v)*48.,counts*5.,bias*12.,m.ref[None].expand(len(x),-1,-1)/20.,
                   c["axis"]/20.,(age/16.)[...,None],seen.float()[...,None]),-1)
    assert env.size(-1)==NODE
    dot=((error[:,d]-error[:,s])*u).sum(-1)/m.rest
    norm=(error[:,d]-error[:,s]).norm(dim=-1)/m.rest
    dv=avg-v
    projected=((dv[:,d]-dv[:,s])*u).sum(-1)/m.rest
    nseen=seen[:,s].float()+seen[:,d].float()
    touch=(nseen>0)&live
    observed_edges=live&~failed&(nseen==2)
    meta=torch.stack((dot*200.,norm*120.,projected*55.,nseen/2.,known.float(),failed.float(),
                      hazard.clamp(0.,3.),m.dirfeat[:,0].expand_as(dot),m.dirfeat[:,1].expand_as(dot),
                      m.dirfeat[:,2].expand_as(dot),((error[:,s]+error[:,d]).norm(dim=-1))*60.,
                      (counts[:,s,1]+counts[:,d,1]),(age[:,s]+age[:,d])/32.,live.float()),-1)
    info=torch.cat((edge,meta),-1)
    assert info.size(-1)==EDGE
    return dict(node=env.clamp(-12.,12.),edge=info.clamp(-12.,12.),active=observed_edges,
                root=m.pieces(observed_edges),seen=seen,touch=touch,known=known,broken=failed,error=error)


class MotionObserver(nn.Module):
    """At an actual sensor time, attend within observed fragments and live observed neighbors."""
    def __init__(self):
        super().__init__()
        self.inp=nn.Linear(NODE,32)
        self.fragment=FragmentAttention()
        self.spatial=ParticleAttention()
        self.out=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,4))
        nn.init.normal_(self.out[1].weight,std=.004)
        nn.init.zeros_(self.out[1].bias)

    def forward(self,m,a):
        seen=a["seen"][...,None]
        token=self.inp(a["node"].float())
        z=self.fragment(m,token,a["root"].long())
        z=self.spatial(m,z,a["edge"][...,:12].float(),a["active"])
        corr=self.out(z).float()
        # Estimate bounded corrections. No observed velocities are supplied.
        dx=.95*a["error"]+.0015*torch.tanh(corr[...,:2])
        dv=2.*a["error"]+.050*torch.tanh(corr[...,2:])
        return (torch.where(seen,dx,0.),torch.where(seen,dv,0.),torch.where(seen,z,0.))


class MaterialObserver(nn.Module):
    """Per-bond recurrent cross-attention. The only memory writes happen on a real packet."""
    def __init__(self):
        super().__init__()
        self.hint=nn.Linear(EDGE,WIDTH)
        self.endpoints=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,2*WIDTH))
        self.prior=nn.Parameter(torch.randn(WIDTH)*.025)
        self.history=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,2*WIDTH))
        self.observation=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,3*WIDTH))
        self.post=Residual(WIDTH)
        self.read=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,5))

    def forward(self,m,a,nodes,old,remember):
        # Each query reads the two visible endpoints, itself and a previous state or a learned prior.
        b,e=len(nodes),m.e
        seen=a["seen"]
        base=self.prior.expand(b,e,-1)
        past=old if remember and old is not None else base
        z=self.hint(a["edge"].float())
        q,ko,vo=self.observation(z).reshape(b,e,3,2,8).unbind(2)
        kn,vn=self.endpoints(nodes.detach()).reshape(b,m.n,2,2,8).unbind(2)
        kh,vh=self.history(past).reshape(b,e,2,2,8).unbind(2)
        def score(k):
            return (q*k).float().sum(-1)*(8**-.5)
        left=score(kn[:,m.s]).masked_fill(~seen[:,m.s,None],-1.e12)
        right=score(kn[:,m.d]).masked_fill(~seen[:,m.d,None],-1.e12)
        own,his=score(ko),score(kh)
        # Symmetric reduction order keeps the edge invariant to an endpoint swap.
        hi=torch.maximum(torch.maximum(left,right),torch.maximum(own,his))
        l,r,o,h=[(s-hi).exp() for s in (left,right,own,his)]
        den=(l+r)+(o+h)
        l,r,o,h=[(v/den)[...,None].to(q.dtype) for v in (l,r,o,h)]
        context=(l*vn[:,m.s]+r*vn[:,m.d])+(o*vo+h*vh)
        state=self.post(z,context.flatten(2))
        znext=torch.where(a["touch"][...,None],state.float(),old if old is not None else base)
        y=self.read(znext).float()
        k=2.+.65*y[...,0].tanh()
        c=.072+.034*y[...,1].tanh()
        sk=.06+.52*y[...,2].sigmoid()
        sc=.0015+.022*y[...,3].sigmoid()
        logit=y[...,4]-2.5
        return znext,torch.stack((k,c,sk,sc,logit.sigmoid()),-1),logit


class Observer(nn.Module):
    """Matched I and M material branches share one state correction, never its gradient."""
    def __init__(self):
        super().__init__()
        self.motion=MotionObserver()
        self.memory=MaterialObserver()
        self.instant=MaterialObserver()
        self.instant.load_state_dict(self.memory.state_dict())

    def material(self,m,a,nodes,old,remember=True):
        return (self.memory if remember else self.instant)(m,a,nodes,old,remember)
