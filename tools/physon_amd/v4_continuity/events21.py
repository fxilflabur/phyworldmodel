"""One prediction per *received* exposure. No true event time, future pixels or oracle inputs."""
import torch
from torch import nn
from torch.nn import functional as F
from observer13 import CausalBlock
from transformer4 import Residual
from volume13 import DATES


def available(x):
    return (x[...,18]>0).sum(-1)>=6


def dynamics(x):
    # The polynomial displacement, first differences, and curvature of the optical innovation.
    pos=x[...,6:18]
    assert DATES==(8,20,32,44,56,68,80,96)
    slot=torch.arange(x.size(1),device=x.device)
    dt=torch.where(slot==0,8.,torch.where(slot==7,16.,12.))[:,None,None]
    velocity=(pos-torch.cat((torch.zeros_like(pos[:,:1]),pos[:,:-1]),1))*12./dt
    rise=velocity-torch.cat((torch.zeros_like(velocity[:,:1]),velocity[:,:-1]),1)
    return velocity.clamp(-8.,8.),rise.clamp(-8.,8.)


def explicit(x):
    v,a=dynamics(x)
    norm=lambda q:q[...,3:6].square().sum(-1).mean(-1).sqrt()
    level=norm(a)
    # Ascending innovations may point to an exogenous acceleration.
    return level, norm(v), norm(x[...,6:18])


class EventStream(nn.Module):
    """Causal temporal attention per point, spatial pooling, then causal event decoding."""
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(59,48)
        self.time=CausalBlock(48)
        self.spatial=CausalBlock(48)
        self.modes=nn.Parameter(torch.randn(4,6,8)*.22)
        self.norm=nn.LayerNorm(48)
        self.kv=nn.Linear(48,96)
        self.combine=Residual(48)
        self.embed=nn.Linear(4*48+9,64)
        self.stream=nn.ModuleList([CausalBlock(64),CausalBlock(64)])
        self.out=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,4))
        self.proposal=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,6))

    def forward(self,x):
        b,t,n,c=x.shape
        v,a=dynamics(x)
        h=self.project(torch.cat((x,v,a),3))
        h=self.time(h.transpose(1,2).reshape(b*n,t,48)).view(b,n,t,48).transpose(1,2)
        h=self.spatial(h.reshape(b*t,n,48),False)
        key,val=self.kv(self.norm(h)).view(b*t,n,2,6,8).permute(2,0,3,1,4).unbind(0)
        q=self.modes.transpose(0,1)[None].to(key.dtype).expand(b*t,-1,-1,-1)
        s=F.scaled_dot_product_attention(q,key,val)
        pooled=self.combine(q.transpose(1,2).flatten(-2),s.transpose(1,2).flatten(-2))
        summary=torch.stack([*explicit(x),x[...,18].mean(-1),x[...,19].mean(-1),x[...,20].mean(-1),
                              x[...,31].mean(-1),x[...,32].mean(-1),x[...,33].mean(-1)],2)
        z=self.embed(torch.cat((pooled.reshape(b,t,-1).float(),summary),-1))
        for block in self.stream:
            z=block(z)
        raw=self.proposal(h).float().view(b,t,n,6)
        dx=x[...,9:12]/30.+.075*raw[...,:3].tanh()
        dv=v[...,3:6]/3.6+.50*raw[...,3:].tanh()
        motion=torch.cat((dx,dv),-1)
        return self.out(z).float(),motion-motion.mean(2,keepdim=True)


def objective(model,d,ix):
    logit,move=model(d["signal"][ix].float())
    labels=d["labels"][ix].float()
    raw=F.binary_cross_entropy_with_logits(logit,labels,reduction="none")
    loss=raw[...,0]+raw[...,1]+.55*raw[...,2]+.7*raw[...,3]
    dx,dv=(move-d["target"][ix].float()).split(3,-1)
    rho=lambda a:(torch.sqrt(1.+a.square())-1.).mean()
    return loss.mean()+.35*rho(dx*85.)+.28*rho(dv*8.)+.15*rho((dx+.14*dv)*50.)


def predictor(logits):
    p=logits.sigmoid()
    # The recent-event output can drop after an alarm. Never turn on all subsequent events.
    return .62*p[...,1]+.38*p[...,0]


def alarms(scores,valid,threshold):
    candidate=(scores>=threshold)&valid
    events=[]
    for j in range(candidate.shape[-1]):
        at=candidate[...,j]
        if events:
            at=at&~events[-1]
        events.append(at)
    return torch.stack(events,-1)


class Detector:
    """Online interface. Rejects out-of-order updates, even when no camera observed a point."""
    def __init__(self,model,threshold):
        self.model=model
        self.threshold=threshold
        self.rows=[]

    @torch.no_grad()
    def push(self,step,innovation):
        if len(self.rows)>=len(DATES) or step!=DATES[len(self.rows)]:
            raise ValueError("Expected next scheduled exposure")
        if innovation.ndim!=3 or innovation.shape[1:]!=(150,35) or not innovation.isfinite().all():
            raise ValueError("Expected current calibrated exterior innovations")
        self.rows.append(innovation.clone())
        x=torch.stack(self.rows,1)
        logit,proposed=self.model(x)
        score=predictor(logit)
        flags=alarms(score,available(x),self.threshold)
        return flags[:,-1],score[:,-1],proposed[:,-1]
