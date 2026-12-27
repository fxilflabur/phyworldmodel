"""Per-specimen support projection constrained jointly by estimated live cost and force utility."""
import torch
from policy20 import Shield,split
from revision8 import RevisedWorld
from memory11 import CLOCK


def project(p,load,base,alive,cfg):
    # Estimate how much force would remain under the stopped LATCH weighting on this state.
    power,floor,cap,want,prior_guard,stride=cfg
    p=p.clamp(.00001,.99999)
    priority=(p.logit()+power*(load/.105).clamp(.005,7.).log()).clamp(-24.,21.)
    cost=(1.-p)*alive
    benefit=p*load*alive
    previous=(base*cost).sum(1,keepdim=True)
    ceiling=previous*cap
    minimum=previous*floor
    baseline=(base*benefit).sum(1,keepdim=True)
    remaining=(benefit*(1.-base)).sum(1,keepdim=True)
    target=baseline+want*remaining
    # Both constraints are monotone in this price. The support cap always has priority.
    left=torch.full_like(previous,-26.)
    right=torch.full_like(previous,27.)
    for _ in range(17):
        price=.5*(left+right)
        weight=.99*((priority-price)/.205).sigmoid()
        spend=(cost*weight).sum(1,keepdim=True)
        utility=(benefit*weight).sum(1,keepdim=True)
        enough=(spend>=ceiling)|((spend>=minimum)&(utility>=target))
        left=torch.where(enough,price,left)
        right=torch.where(enough,right,price)
    loss=.99*((priority-right)/.205).sigmoid()*alive
    spend=(cost*loss).sum(1,keepdim=True)
    gain=((benefit*loss).sum(1,keepdim=True)-baseline)/remaining.clamp_min(1.e-6)
    info=torch.cat((spend,ceiling,spend/previous.clamp_min(1.e-6),gain),1)
    return loss,info


class Protected(Shield):
    def configure20(self,models,params):
        power,minimum,cap,target,guard,stride=params
        self.configure(models["calibrated"],models["kv"],("student",power,cap,cap,guard,stride,0.))
        self.policy20=params
        return self

    def law(self,raw,st):
        if self.frame<48:
            return RevisedWorld.law(self,raw,st)
        if self.frame in CLOCK and self.last_step!=self.frame:
            self.last_step=self.frame
            self.update(st)
        power,floor,cap,want,guard,stride=self.policy20
        j=self.ticks20%8
        if j%stride==0:
            first,mid,end,last=self.horizons.unbind(-1)
            t=min(j+.5*(stride-1),7.)
            p=torch.lerp(first,mid,t*.25) if t<4. else torch.lerp(mid,end,(t-4.)/3.)
            force=st.abs()*self.posterior[...,0]
            self.effective,account=project(p,force,self.past,self.first>256,self.policy20)
            self.budgets.append(account)
        k,dh,inc=RevisedWorld.law(self,raw,st)
        if guard:
            shield=1.-guard*(1.-self.horizons[...,2]).square()
            dh,inc=dh*shield,inc*shield
        self.ticks20+=1
        return k,dh,inc


def fork(start,models,params):
    w=split(start,Protected).configure20(models,params)
    w.advance(64)
    return w.output()


def run(m,base,entry,view,series,models,params):
    if tuple(q.frame for q in series)!=(36,40,44,48):
        raise ValueError("Chronological observations through 48 required")
    w=Protected(m,base,entry,view).configure20(models,params)
    w.record=[]
    for p in series:
        w.advance(p.frame)
        w.observe(p)
    w.advance(64)
    return w.output()
