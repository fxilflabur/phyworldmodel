"""Same-clock counterfactual LATCH reference, no future frame or reference solver inputs."""
import torch
from engine7 import World
from revision8 import RevisedWorld
from memory11 import CLOCK
from policy20 import Shield,split


def solve(level,p,prior,active,load0,loss0,setting):
    # Soft support loss and absolute force are read at this substep only.
    power,ratio,goal,credit,guard,step=setting
    cost=(1.-p)*active
    benefit=p*level*active
    start=(cost*prior).sum(1,keepdim=True)
    actual=torch.where(active,prior,1.)
    surplus=((loss0-actual)*(1.-p)).sum(1,keepdim=True)
    cap=(ratio*start+credit*surplus).clamp_min(0.)
    cap=torch.minimum(cap,start*.91)
    current=benefit.sum(1,keepdim=True)
    demand=current-((p*load0).sum(1,keepdim=True)*(1.-goal))
    priority=p.clamp(.00001,.99999).logit()+power*(level/.105).clamp(.005,7.).log()
    left=torch.full_like(start,-27.)
    right=torch.full_like(start,27.)
    for _ in range(17):
        q=.5*(left+right)
        w=.99*((priority-q)/.205).sigmoid()
        expense=(w*cost).sum(1,keepdim=True)
        saving=(w*benefit).sum(1,keepdim=True)
        stop=(expense>=cap)|((saving>=demand)&(expense>=.38*start))
        left=torch.where(stop,q,left)
        right=torch.where(stop,right,q)
    loss=.99*((priority-right)/.205).sigmoid()*active
    loss=loss*torch.minimum(torch.ones_like(cap),cap/(loss*cost).sum(1,keepdim=True).clamp_min(.000001))
    spent=(loss*cost).sum(1,keepdim=True)
    return loss,torch.cat((spent,cap,spent/start.clamp_min(.0001),surplus),1)


class Paired(Shield):
    def attach_control(self,nets,params,shadow):
        self.configure(nets["calibrated"],nets["kv"],("student",2.,.6,.6,.0,4,.0))
        self.rule20=params
        self.base_force,self.base_loss=shadow
        self.last_confidence=None
        return self

    def law(self,raw,st):
        if self.frame<48:
            return RevisedWorld.law(self,raw,st)
        if self.frame in CLOCK and self.last_step!=self.frame:
            self.last_step=self.frame
            self.update(st)
        tick=self.ticks20
        stride=self.rule20[-1]
        k,risk,inc=World.law(self,raw,st)
        active=self.first>256
        if tick%stride==0:
            i=tick%8
            z=min(i+.5*(stride-1),7.)
            x,y,u,_=self.horizons.unbind(-1)
            p=torch.lerp(x,y,z*.25) if z<4 else torch.lerp(y,u,(z-4.)/3.)
            if self.last_confidence is None:
                self.last_confidence=p
            else:
                # Stopped probability before hard commit. The unused dead-edge tokens do not vote.
                self.last_confidence=torch.where(active,p,self.last_confidence)
            self.effective,info=solve(k*st.abs(),self.last_confidence,self.past,active,
                       self.base_force[:,tick],self.base_loss[:,tick],self.rule20)
            self.budgets.append(info)
        factor=1.-self.rule20[4]*(1.-self.horizons[...,2]).square()
        self.ticks20+=1
        return k*torch.where(active,1.-self.effective,1.),risk*factor,inc*factor


def adjusted(prefix,nets,params,reference):
    # The complete baseline is convenient for batching; law indexes only the current tick.
    w=split(prefix,Paired).attach_control(nets,params,(reference["post_force"],reference["post_loss"]))
    w.advance(64)
    z=w.output()
    return z
