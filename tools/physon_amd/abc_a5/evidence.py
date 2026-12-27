"""Image-only evidence for the two physical hypotheses. No private state or incident edge IDs."""
import torch,numpy as np
from torch import nn
import torch.nn.functional as F
from trial import W,S,RECORD,SEEDS,PREFIX,SPLIT,locked,now,profile,digest,read
from world import start,runtime,domain,energy,frozen,missing,LEVELS,CORE
BATCH=32
TIMES=(20,32,44)
D=48


def live_signal(m,rig,p,low,high,frames):
    """Residuals at predicted locations, not reference coordinates. Visibility is an observed quantity."""
    from matter16 import specimen
    from grid19 import sample
    from rig13 import raster
    axes=m.axes(p);b=len(axes)
    data=[];score=0.;span=0.;observed=0.
    xyz=(m.ref[m.faces]*2./(m.eta-1.))[None].expand(b,-1,-1)
    for t in TIMES:
        frame=frames[t]
        left,right=low.frames[t][0],high.frames[t][0]
        midpoint=.5*(left+right)
        dy,quality=sample(rig,midpoint,frame,len(m.faces))
        e=specimen(dy,axes)
        diff=specimen(left[:,m.faces]-right[:,m.faces],axes)
        valid=quality[...,None]
        a=(e*diff).sum(-1)
        s=diff.square().sum(-1)
        numerator=quality*a
        denominator=quality*s
        # A small visible displacement has a higher reliability than a fully occluded one.
        score=score+numerator.sum(1)
        span=span+denominator.sum(1)
        observed=observed+quality.sum(1)
        ratio=a/(s+2.e-5)
        # Two direct residual readings, each evaluated from the same packet.
        residual=[]
        for x in (left,right):
            dx,q=sample(rig,x,frame,len(m.faces))
            residual.append(torch.stack([q,dx.norm(dim=2)*80.],2))
        feat=torch.cat((xyz,valid,valid*e*120.,diff*80.,(numerator*10000.)[...,None],
                        (denominator*10000.)[...,None],(ratio*quality)[...,None],*residual),2)
        data.append(feat.clamp(-6.,6.))
    tokens=torch.stack(data,2)
    aggregate=torch.stack((score/(span+1.e-5),torch.log1p(span*1.e4),observed/(len(m.faces)*len(TIMES))),1)
    assert tokens.size(-1)==17
    return tokens,aggregate.clamp(-8.,8.)


def observe_after(m,rig,p,z,low,high,packets,amp,visibility):
    h,x=live_signal(m,rig,p,low,high,packets)
    raw=torch.stack([z["material"].mean(1),z["sd"].mean(1),z["prob"].mean(1),
                     z["absent"].float().mean(1),visibility,amp],1)
    context=torch.cat((x,raw,p["materials"].flatten(1)),1)
    assert context.shape[1]==13
    return dict(h=h,context=context)


class Attention(nn.Module):
    def __init__(self,d=D):
        super().__init__()
        self.norm=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.out=nn.Linear(d,d)
        self.feed=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*2),nn.GELU(),nn.Linear(d*2,d))

    def forward(self,x):
        n,t,d=x.shape
        q,k,v=self.qkv(self.norm(x)).view(n,t,3,4,d//4).transpose(1,3).unbind(2)
        y=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(n,t,d)
        x=x+self.out(y)
        return x+self.feed(x)


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.time=nn.Parameter(.15*torch.randn(1,3,D))
        self.sensor=nn.Linear(17,D)
        self.temporal=nn.Sequential(Attention(),nn.LayerNorm(D))
        self.query=nn.Linear(13,D)
        self.cross=nn.Sequential(Attention(),Attention(),nn.LayerNorm(D))
        self.gate=nn.Linear(D,1)

    def forward(self,h,context):
        b,n,t,d=h.shape
        s=self.temporal(self.time+self.sensor(h.float().flatten(0,1)))[:,-1].view(b,n,D)
        logits=self.gate(self.cross(torch.cat([self.query(context.float())[:,None],s],1))[:,0]).flatten().float()
        return torch.where(context[:,2]>0.,logits,torch.zeros_like(logits))


def prob(net,payload,temp):
    return torch.sigmoid(net(payload["h"],payload["context"])/temp)


def analytic(payload,temp):
    c=payload["context"]
    return (c[:,0]*temp).sigmoid()


def prestate(m,p,z,net,h):
    return [start(m,p,z,net,t,h) for t in LEVELS]
