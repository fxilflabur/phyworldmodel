"""Second-event Transformer conditioned on causal FT18R state innovations.

This module can run on a single specimen. No generator, labels or paired observations are needed.
"""
import torch
from torch import nn
from torch.nn import functional as F
from common import solid
from volume13 import DATES
from observer13 import CausalBlock
from transformer4 import Residual
from monitor18 import features
from matter16 import lab
from forecast21 import VolumeView
from memory22 import jump
from events21 import dynamics,available


def previous_stream(app,m,rig,p,z):
    if m.shape!=(6,5,5) or m.cut:
        raise ValueError("Existing per-point observer requires the base geometry")
    u=app.primary
    return app.final.TerminalStream(VolumeView(m),rig,solid(app),p,z,u.parent.model(15),
                                   u.model("A"),app.policy["alarm"],app.model("A"),app.policy["terminal"])


def latest(stream):
    # The current innovation is computed *before* FT18R writes the arriving frame.
    local=features(stream.records[-1])
    dry=stream.history[-1]
    status=stream.audit[-1][:,:2]
    return torch.cat((local,dry,status[:,None].expand(-1,local.size(1),-1)),2)


def candidates(signal):
    active=signal[:,:,0,70]>.5
    order=active.long().cumsum(1)
    first=active&(order==1)
    # One complete exposure between alerts. Reject all masked data even with old evidence.
    elapsed=first.long().cumsum(1).cumsum(1)-1
    ready=(elapsed>=2)&available(signal)
    return first,ready,elapsed


def emit(signal,score,cut):
    first,ready,_=candidates(signal)
    second=(score>=cut)&ready
    second=second&(second.long().cumsum(-1)==1)
    return first|second,second


def rule_scores(x):
    v,a=dynamics(x)
    norm=lambda q:q.square().sum(-1).mean(-1).sqrt()
    amplitude=norm(x[...,9:12])
    velocity=norm(v[...,3:6])
    bend=norm(a[...,3:6])
    direct=norm(x[...,12:15])
    prev=torch.cat((amplitude[:,:1],amplitude[:,:-1]),1)
    return dict(amplitude=amplitude,velocity=velocity,curvature=bend,direct=direct,
                growth=amplitude-prev,normalized=amplitude/(.10+prev))


class Repeat(nn.Module):
    """Temporal attention per point, spatial cross-attention and causal alarm readout."""
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(72+24+1,48)
        self.time=CausalBlock(48)
        self.spatial=CausalBlock(48)
        self.modes=nn.Parameter(torch.randn(4,6,8)*.2)
        self.norm=nn.LayerNorm(48)
        self.kv=nn.Linear(48,96)
        self.combine=Residual(48)
        self.embed=nn.Linear(4*48+8,64)
        self.stream=nn.ModuleList([CausalBlock(64),CausalBlock(64)])
        self.classify=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,3))
        self.movement=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,6))

    def forward(self,x):
        b,t,n,c=x.shape
        _,_,elapsed=candidates(x)
        clock=elapsed.float()*.25
        v,a=dynamics(x)
        augmented=torch.cat((x,v,a,clock[:,:,None,None].expand(-1,-1,n,1)),3)
        h=self.project(augmented)
        h=self.time(h.transpose(1,2).reshape(b*n,t,48)).view(b,n,t,48).transpose(1,2)
        h=self.spatial(h.reshape(b*t,n,48),False)
        key,val=self.kv(self.norm(h)).view(b*t,n,2,6,8).permute(2,0,3,1,4).unbind(0)
        q=self.modes.transpose(0,1)[None].to(key.dtype).expand(b*t,-1,-1,-1)
        s=F.scaled_dot_product_attention(q,key,val)
        small=self.combine(q.transpose(1,2).flatten(-2),s.transpose(1,2).flatten(-2))
        physical=torch.stack([*rule_scores(x).values(),clock,x[...,18].mean(-1)],2)
        z=self.embed(torch.cat((small.reshape(b,t,-1).float(),physical),-1))
        for layer in self.stream:
            z=layer(z)
        move=self.movement(h).float().view(b,t,n,6)
        move=torch.cat((.045*move[...,:3].tanh(),.30*move[...,3:].tanh()),3)
        return self.classify(z).float(),move-move.mean(2,keepdim=True)


def probability(logits):
    p=logits.sigmoid()
    return .65*p[...,1]+.35*p[...,2]


def objective(model,d,ix):
    x=d["signal"][ix].float()
    y=d["target"][ix].float()
    t=d["labels"][ix].float()
    logit,move=model(x)
    fresh=t[...,1]
    use=candidates(x)[1].float()
    bce=F.binary_cross_entropy_with_logits(logit,t,reduction="none")
    classification=(bce[...,0]*.35+bce[...,1]+bce[...,2]*.7)*(.15+.85*use)
    dx,dv=(move-y).split(3,-1)
    rho=lambda a:(torch.sqrt(1.+a.square())-1.).mean((2,3))
    residual=(rho(dx*90.)+.65*rho(dv*9.)+.35*rho((dx+.15*dv)*55.))
    return (classification+.1*residual*(.15+3.*fresh)).mean()


class Live:
    def __init__(self,app,m,rig,p,z,net,threshold,gain):
        self.stream=previous_stream(app,m,rig,p,z)
        self.m,self.net=m,net
        self.cut,self.gain=threshold,gain
        self.rows=[]
        self.decisions=[]
        self.jumps=[]
        self.closed=False

    @torch.no_grad()
    def push(self,packet):
        j=len(self.decisions)
        if self.closed or j>=len(DATES) or packet.step!=DATES[j]:
            raise ValueError("Only consecutive camera slots may be submitted")
        self.stream.frame(packet)
        self.rows.append(latest(self.stream))
        x=torch.stack(self.rows,1)
        logits,move=self.net(x)
        prob=probability(logits)
        fire,repeat=emit(x,prob,self.cut)
        self.decisions.append(torch.stack((fire[:,-1].float(),repeat[:,-1].float(),prob[:,-1]),1))
        # A second incident can trigger one extra measurement correction. Charge work and impulse.
        w=self.stream.w
        change=lab(move[:,-1].reshape(len(x),self.m.bound,2,3),self.stream.frame0.axes)
        correction=change*repeat[:,-1,None,None,None]*self.gain
        dx,dv=torch.zeros_like(w.x),torch.zeros_like(w.v)
        dx[:,:self.m.bound]=correction[:,:,0]
        dv[:,:self.m.bound]=correction[:,:,1]
        self.jumps.append(jump(w,dv,dx))
        return self.decisions[-1].clone()

    @torch.no_grad()
    def finish(self):
        if self.closed or len(self.rows)!=8:
            raise ValueError("Expected eight slots, with explicit blanks")
        self.closed=True
        output=self.stream.finish()
        output["secondary"]=torch.stack(self.jumps,1)
        return output,torch.stack(self.decisions,1),torch.stack(self.rows,1)
