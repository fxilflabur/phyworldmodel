"""Online commitment at the first observable post-intervention instant. No privileged inputs."""
import torch
from torch import nn
from transformer4 import Temporal,Residual
from local15 import PerNode,context,zero_center
from matter16 import lab
from volume13 import DATES


def evidence(records):
    if len(records)!=4:
        raise ValueError("Exactly four observations required")
    state,_=context(records)
    z=state[:,:150]
    # Physical displacement candidates, reliability, timing and magnitude (not the shock indicator).
    dis=z[...,9:21]
    intensity=dis.reshape(*dis.shape[:-1],4,3).norm(dim=-1)
    drift=(dis[...,3:6]-dis[...,:3]).norm(dim=-1,keepdim=True)
    return torch.cat((dis,z[...,21:22],z[...,24:26],z[...,28:29],intensity,drift),-1).contiguous()


def rms(signal):
    return signal[:,:,-1,3:6].square().sum(-1).mean(1).sqrt()/30.


class Trust(nn.Module):
    def __init__(self):
        super().__init__()
        self.time=Temporal(21,32,4)
        self.cls=nn.Parameter(torch.randn(4,8)*.25)
        self.norm=nn.LayerNorm(32)
        self.read=nn.Linear(32,64)
        self.post=Residual(32)
        self.score=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,1))

    def forward(self,signal):
        b,n=signal.shape[:2]
        z=self.time(signal)
        k,v=self.read(self.norm(z)).reshape(b,n,2,4,8).unbind(2)
        a=(k.float()*self.cls).sum(-1).mul(.353553).softmax(1)
        pooled=(a[...,None]*v).sum(1).flatten(1)
        return self.score(self.post(self.cls.flatten()[None].expand(b,-1),pooled)).float().flatten()


class Adaptive(PerNode):
    def __init__(self,geom,rig,base,public,estimate,local,trust,gain=(.95,.75),mode="trust",threshold=None):
        if mode not in ("trust","rms","always"):
            raise ValueError(mode)
        world=geom.chamber(public,base,estimate["material"],estimate["absent"])
        mat=public["shell"].float().clone()
        mat[:,geom.core]=estimate["material"]
        super().__init__(rig,world,public,None,local,mat,"local",gain)
        self.mode,self.trust,self.threshold=mode,trust,threshold
        self.active=self.prob=self.rms=None

    @torch.no_grad()
    def frame(self,packet):
        t=packet.step
        if self.done or len(self.changes)>=len(DATES) or t!=DATES[len(self.changes)]:
            raise ValueError("Invalid observation sequence")
        w,m=self.w,self.m
        packet.check(len(w.x),w.x.device)
        w.advance(t)
        obs=self.frame0.inspect(w,packet,self.last,self.material)
        self.records.append(obs)
        local=torch.zeros_like(torch.cat((w.x,w.v),-1))
        if t==44:
            s=evidence(self.records)
            self.rms=rms(s)
            self.prob=self.trust(s).sigmoid()
            seen=(s[:,:,-1,15]>0).any(1)
            flag=(self.rms>=self.threshold if self.mode=="rms" else
                  (self.prob>=.5 if self.mode=="trust" else torch.ones_like(seen)))
            self.active=seen&flag
        if t>=44:
            z,cam=context(self.records)
            change=self.net(z,cam,w.live)
            lx,lv=change.split(3,-1)
            lx=zero_center(m,(lx*self.setting[0]).clamp(-.12,.12))
            lv=zero_center(m,(lv*self.setting[1]).clamp(-.5,.5))
            # Known striker state, zero centroid motion for the equal-mass target.
            mask=self.active[:,None,None]&(~m.right.bool()[None,:,None])
            local=torch.cat((lab(lx,self.frame0.axes),lab(lv,self.frame0.axes)),-1)*mask
            w.assimilate(local[...,:3],local[...,3:])
        self.changes.append((t,local,obs["mask"]))
        self.last=t

    @torch.no_grad()
    def finish(self):
        y=super().finish()
        y.update(active=self.active,prob=self.prob,rms=self.rms)
        return y


def prefix(geom,rig,base,public,estimate,shots):
    # Reuse the same causally propagated prior without updates through t=44.
    from local15 import LocalBasis
    w=geom.chamber(public,base,estimate["material"],estimate["absent"])
    mat=public["shell"].float().clone()
    mat[:,geom.core]=estimate["material"]
    reader=LocalBasis(rig,public)
    tape=[]
    previous=0
    for j,t in enumerate(DATES[:4]):
        w.advance(t)
        q=reader.inspect(w,shots["quiet"][j],previous,mat)
        if j<3:
            tape.append(q)
        else:
            r=reader.inspect(w,shots["flex"][j],previous,mat)
            return evidence(tape+[q]),evidence(tape+[r])
        previous=t
