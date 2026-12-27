"""Streaming reliability from a no-correction prediction and legal arrived packets only."""
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import Residual
from observer13 import CausalBlock
from matter16 import lab
from volume13 import DATES
from local15 import LocalBasis,context,zero_center,PerNode


def features(state):
    z=state["node"][:,:150]
    a=state["camera"][:,:150]
    d=z[...,9:21].view(*z.shape[:2],4,3)
    mag=d.norm(dim=-1)
    w=a[...,3:]
    good=(w>0).float()
    displacement=a[...,:3]
    den=w.sum(-2).clamp_min(.3)
    center=(displacement*w).sum(-2)/den
    spread=(((displacement-center[:,:,None])**2*w).sum(-2)/den).sum(-1,keepdim=True).sqrt()
    # Separate deformation, optical support and disagreement among calibrated views.
    return torch.cat((z[...,:3],z[...,6:22],z[...,24:29],mag,center,spread,
                     good.mean(-2),w.mean(-2),(d[...,1,:]-d[...,0,:]).norm(dim=-1,keepdim=True)),-1).contiguous()


def score_features(z):
    """RMS of the current smoothed displacements in the local reference frame."""
    mode=z[...,9:12]
    size=mode.square().sum(-1).mean(-1).sqrt()/30.
    return size


class Reliability(nn.Module):
    def __init__(self):
        super().__init__()
        self.point=nn.Linear(35,32)
        self.minorm=nn.LayerNorm(32)
        self.pool=nn.Linear(32,64)
        self.bag=nn.Parameter(torch.randn(4,4,8)*.3)
        self.attend=Residual(32)
        self.reduce=nn.Linear(4*32+8,64)
        self.position=nn.Parameter(torch.randn(8,64)*.12)
        self.layers=nn.ModuleList([CausalBlock(64),CausalBlock(64)])
        self.read=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,3))

    def encode(self,z):
        # z is [B,T,150,35]. Spatial query heads share keys and values, never other specimens.
        b,t,n,_=z.shape
        h=self.point(z)
        k,v=self.pool(self.minorm(h)).view(b*t,n,2,4,8).permute(2,0,3,1,4).unbind(0)
        q=self.bag.transpose(0,1)[None].to(k.dtype).expand(b*t,-1,-1,-1)
        a=F.scaled_dot_product_attention(q,k,v)
        token=self.attend(q.transpose(1,2).flatten(2),a.transpose(1,2).flatten(2))
        norm=z[...,24:28].square().mean(-2).sqrt()
        qual=z[...,31:35].mean(-2)
        return self.reduce(torch.cat((token.reshape(b,t,128).float(),norm,qual),-1))

    def read_stream(self,encoded):
        y=encoded+self.position[None,:encoded.size(1)]
        for layer in self.layers:
            y=layer(y,True)
        return self.read(y).float()

    def forward(self,z):
        return self.read_stream(self.encode(z))


def configuration(g,p,est):
    mat=p["shell"].float().clone()
    mat[:,g.core]=est["material"]
    return mat


def no_update(g,net,p,est):
    return g.chamber(p,net,est["material"],est["absent"])


def predicted(g,rig,net,p,est,sequences):
    """Training/score fast path. Compute the unmodified prior once for the paired acquisition."""
    w=no_update(g,net,p,est)
    basis=LocalBasis(rig,p)
    last=0
    mat=configuration(g,p,est)
    frames={k:[] for k in sequences}
    for j,t in enumerate(DATES):
        w.advance(t)
        for key,values in sequences.items():
            packet=values[j]
            if packet.step!=t:
                raise ValueError("Invalid exposure order")
            frames[key].append(features(basis.inspect(w,packet,last,mat)))
        last=t
    return w.finish(),{k:torch.stack(v,1) for k,v in frames.items()}


def decisions(z,logits,opt,method):
    n=z.shape[1]
    dates=z.new_tensor(DATES[:n])
    available=(z[...,18]>0).sum(-1)>=6
    scores=logits[...,0].sigmoid()
    rms=score_features(z)
    if method=="threshold":
        request=rms>=opt["threshold"]
    elif method=="change":
        floor=rms[:,:1]
        request=(rms-floor)>=opt["change"]
    elif method=="always":
        request=torch.ones_like(available)
    elif method in ("learned","instant"):
        request=scores>=opt["prob"]
    else:
        raise ValueError(method)
    trigger=request&available
    chosen=trigger if method=="instant" else trigger.int().cummax(1).values.bool()
    first=torch.where(trigger,dates[None],200.).amin(1)
    return chosen&available,first,scores,rms


class Online(PerNode):
    def __init__(self,g,rig,net,p,est,point,gate,opt,method="learned",preset=None):
        mat=configuration(g,p,est)
        super().__init__(rig,no_update(g,net,p,est),p,None,point,mat,"local",opt["gain"])
        self.dry=no_update(g,net,p,est) if preset is None else None
        self.history=[]
        self.audit=[]
        self.gate,self.opt,self.method,self.preset=gate,opt,method,preset

    @torch.no_grad()
    def frame(self,packet):
        t=packet.step
        j=len(self.changes)
        if self.done or j>=len(DATES) or t!=DATES[j]:
            raise ValueError("Require the next chronological packet")
        w,m=self.w,self.m
        packet.check(len(w.x),w.x.device)
        if self.preset is None:
            self.dry.advance(t)
            self.history.append(features(self.frame0.inspect(self.dry,packet,self.last,self.material)))
            z=torch.stack(self.history,1)
            decisions_now=decisions(z,self.gate(z),self.opt,self.method)
            flag,at,prob,rms=decisions_now
            active,level,value=flag[:,-1],prob[:,-1],rms[:,-1]
        else:
            # Preset contains only causal probabilities/choices. A variable-length prefix is
            # still all that is read at a given step. The online API never accepts a preset.
            mask,_,pr,x=self.preset
            active,level,value=mask[:,j],pr[:,j],x[:,j]
        w.advance(t)
        obs=self.frame0.inspect(w,packet,self.last,self.material)
        self.records.append(obs)
        state,camera=context(self.records)
        dx,dv=self.net(state,camera,w.live).split(3,-1)
        dx=zero_center(m,(dx*self.setting[0]).clamp(-.12,.12))
        dv=zero_center(m,(dv*self.setting[1]).clamp(-.5,.5))
        use=active[:,None,None]&(~m.right.bool()[None,:,None])
        change=torch.cat((lab(dx,self.frame0.axes),lab(dv,self.frame0.axes)),-1)*use
        w.assimilate(change[...,:3],change[...,3:])
        self.changes.append((t,change,obs["mask"]))
        self.audit.append(torch.stack((active.float(),level,value),1))
        self.last=t

    @torch.no_grad()
    def finish(self):
        result=super().finish()
        if self.audit:
            result["monitor"]=torch.stack(self.audit,1)
        return result
