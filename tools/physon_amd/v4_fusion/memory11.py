"""Autonomous material posterior updates use only a stopped physical trajectory."""
import torch
from torch import nn
from transformer4 import Temporal
from physics4 import support
from revision8 import RevisedWorld

CLOCK=(48,50,52,54,56,58,60,62)
D11=20
# minimum risk, maximum blend, stiffness/threshold interpolation, risk bias in log odds
CANDIDATES=((.0,.45,.15,.0),(.0,.7,.15,.0),(.0,.9,.25,.0),(.1,.8,.35,.25),
            (.15,.8,.2,.60),(.25,.9,.15,.80),(.25,.70,.15,.95),(.30,.85,.1,1.20))


class MaterialTime(nn.Module):
    def __init__(self):
        super().__init__()
        self.time=Temporal(D11,24,4)
        self.output=nn.Sequential(nn.LayerNorm(24),nn.Linear(24,3))
        nn.init.constant_(self.output[-1].bias[0],-1.)

    def forward(self,z):
        return self.output(self.time(z)).float()


class Autonomous(RevisedWorld):
    def __init__(self,m,base,entry,view,net=None,settings=None,store=None,rule=False,static=False):
        super().__init__(m,base,entry,view,(1.,.24),True)
        self.forecast=net
        self.parameters11=settings
        self.store=store
        self.rule=rule
        self.static=static
        self.memory=None
        self.original_p=None
        self.effective=None
        self.last_step=-1
        self.updates=[]
        self.samples=[]

    def attenuation(self):
        if getattr(self,"effective",None) is not None:
            return self.effective
        return super().attenuation()

    def state_features(self,strain):
        m=self.m
        live=self.first>256
        if self.original_p is None:
            self.original_p=self.posterior
        mk,mc,sk,sc,miss=self.original_p.unbind(-1)
        r=self.x[:,m.d]-self.x[:,m.s]
        speed=self.v[:,m.d]-self.v[:,m.s]
        opening=(r*speed).sum(-1)/r.norm(dim=-1).clamp_min(.1)/m.rest
        conn=support(m,live)
        a,b=conn[:,m.s],conn[:,m.d]
        z=torch.stack((strain*15.,opening*30.,self.peak*15.,(strain-self.peak)*55.,
                       self.hazard.clamp_max(2.),self.damage,self.q,miss,
                       (mk-2.)/.45,(mc-.072)/.02,sk/.35,sc/.015,
                       (strain-mc)/.014,(self.peak-mc)/.014,
                       self.evidence.float()*.25,self.valid.float(),(2.-a-b)*2.,(a-b).abs()*3.,
                       torch.full_like(strain,(self.frame-48)*.0625),m.rest[None].expand_as(strain)*.5),-1)
        return z.clamp(-6.,6.)

    def update(self,strain):
        z=self.state_features(strain)
        if self.memory is None or self.static:
            self.memory=z[:,:,None].expand(-1,-1,4,-1)
        else:
            self.memory=torch.cat((self.memory[:,:,1:],z[:,:,None]),2)
        live=self.first>256
        if self.store is not None:
            # Training records selected by public strain/geometry alone, never by the target.
            s=self.store
            b=torch.arange(len(s),device=s.device)[:,None]
            self.samples.append((self.memory[b,s].half(),live[b,s]))
            return
        prev=super().attenuation()
        old=self.original_p
        if self.rule:
            change=((self.peak-old[...,1])/.012).sigmoid()
            self.effective=prev+(1.-prev)*.40*change
            ratio=self.effective
        else:
            floor,weight,blend,shift=self.parameters11
            raw=torch.cat([self.forecast(part) for part in self.memory.split(16)])
            ratio=(raw[...,0]+shift).sigmoid()
            # Existing evidence supplies a minimum. Unobserved evolution cannot resurrect a break.
            p=torch.lerp(prev,ratio,weight)
            self.effective=torch.maximum(prev*floor,p).clamp(0.,.99)
            a=(2.+.45*raw[...,1]).clamp(.4,4.)
            c=(.072+.02*raw[...,2]).clamp(.025,.15)
            estimate=torch.stack((a,c),-1)
            prop=torch.lerp(old[...,:2],estimate,blend)
            self.posterior=torch.where(live[...,None],torch.cat((prop,old[...,2:]),-1),self.posterior)
        self.updates.append(torch.stack(((ratio*live).sum(1),(self.effective*live).sum(1),
             ((self.posterior[...,0]-old[...,0]).abs()*live).sum(1),
             ((self.posterior[...,1]-old[...,1]).abs()*live).sum(1)),1))

    def law(self,raw,st):
        if self.frame in CLOCK and self.last_step!=self.frame:
            self.last_step=self.frame
            self.update(st)
        return super().law(raw,st)


@torch.no_grad()
def propagate(m,base,entry,view,seq,net=None,settings=None,store=None,rule=False,static=False):
    if tuple(p.frame for p in seq)!=(36,40,44,48):
        raise ValueError("Only the four scheduled measurements may be consumed")
    if not (store is not None or rule or (net is not None and settings is not None)):
        raise ValueError("Missing rule or learned material dynamics")
    w=Autonomous(m,base,entry,view,net,settings,store,rule,static)
    for p in seq:
        w.advance(p.frame)
        w.observe(p)
    w.advance(64)
    y=w.output()
    y.update(samples=w.samples)
    if w.updates:
        y["dynamic"]=torch.stack(w.updates,1)
    return y
