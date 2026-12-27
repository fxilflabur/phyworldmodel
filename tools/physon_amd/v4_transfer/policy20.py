"""Per-specimen risk allocation on the actual 2D dynamic graph. No reference labels."""
from copy import copy
import torch
from support17 import BudgetTrace,incident,gather
from revision8 import RevisedWorld
from memory11 import CLOCK


def split(stream,kind):
    w=kind.__new__(kind)
    w.__dict__={k:copy(v) if isinstance(v,(list,dict)) else v for k,v in vars(stream).items()}
    w.ledger={k:v.clone() for k,v in stream.ledger.items()}
    w.faults=stream.faults.clone()
    return w


def allocation(p,level,prior,live,slope,ratio):
    p=p.clamp(1.e-5,1.-1.e-5)
    priority=(p.logit()+slope*(level/.105).clamp(.005,7.).log()).clamp(-24.,21.)
    cost=(1.-p)*live
    cap=(prior*cost).sum(1,keepdim=True)*ratio
    a=torch.full_like(cap,-26.)
    b=torch.full_like(cap,27.)
    for _ in range(17):
        middle=.5*(a+b)
        trial=.99*((priority-middle)/.205).sigmoid()
        too_much=(trial*cost).sum(1,keepdim=True)>cap
        a=torch.where(too_much,middle,a)
        b=torch.where(too_much,b,middle)
    loss=.99*((priority-b)/.205).sigmoid()*live
    amount=(loss*cost).sum(1)
    return loss,torch.stack((amount,cap[:,0],ratio[:,0],(loss*live).sum(1)),1)


class Shield(BudgetTrace):
    """The four predicted clocks are calibrated at the beginning of each 8-substep block."""
    def configure(self,student,teacher,policy):
        self.student,self.teacher,self.config20=student,teacher,policy
        self.ticks20=0
        self.budgets=[]
        self.last_step=-1
        self.effective=None
        return self

    def update(self,strain):
        mode=self.config20[0]
        state=self.state_features(strain)
        if self.memory is None:
            self.memory=state[:,:,None].expand(-1,-1,4,-1).contiguous()
            self.measures=torch.stack(self.tape,2)
        else:
            self.memory=torch.cat((self.memory[:,:,1:],state[:,:,None]),2)
        live=self.first>256
        near,ok=incident(self.m,state,live)
        outputs=[]
        for j in range(0,len(state),8):
            s=slice(j,j+8)
            all_edges=torch.arange(self.m.e,device=state.device)[None].expand(len(live[s]),-1)
            local,mask=gather(self.m,state[s],live[s],near[s],ok[s],all_edges)
            args=(self.memory[s],self.measures[s],local,mask)
            if mode in ("prior","mix"):
                a=self.teacher(*args)[...,:1].expand(-1,-1,4)
            if mode!="prior":
                b=self.student(*args)
            outputs.append((a if mode=="prior" else .5*(a+b) if mode=="mix" else b).sigmoid())
        self.horizons=torch.cat(outputs)
        self.past=RevisedWorld.attenuation(self)

    def law(self,raw,st):
        if self.frame<48:
            return RevisedWorld.law(self,raw,st)
        if self.frame in CLOCK and self.last_step!=self.frame:
            self.last_step=self.frame
            self.update(st)
        offset=self.ticks20%8
        mode,slope,cap,late,guard,stride,drift=self.config20
        if offset%stride==0:
            # Horizon interpolation cannot condition on a later predicted or measured state.
            a,b,c,final=self.horizons.unbind(-1)
            t=min(7,offset+(stride-1)*.5)
            p=torch.lerp(a,b,t*.25) if t<4 else torch.lerp(b,c,(t-4.)/3.)
            self.current20=p
            live=self.first>256
            level=st.abs()*self.posterior[...,0]
            # Each trajectory spends its own estimated allowance. No batch aggregate enters.
            pressure=(self.past*live).sum(1,keepdim=True)/live.sum(1,keepdim=True).clamp_min(1)
            ratio=pressure.new_full(pressure.shape,cap if self.ticks20<32 else late)
            ratio=(ratio+drift*((pressure-.018)/.030).clamp(-1.,1.)).clamp(.15,1.)
            self.effective,info=allocation(p,level,self.past,live,slope,ratio)
            self.budgets.append(info)
        k,dh,inc=RevisedWorld.law(self,raw,st)
        if guard:
            # Scale new hazard increments before a first commit. This cannot restore a cut.
            scale=1.-guard*(1.-self.horizons[...,2]).square()
            dh,inc=dh*scale,inc*scale
        self.ticks20+=1
        return k,dh,inc

    def output(self):
        out=super().output()
        out["allowance"]=torch.stack(self.budgets,1)
        x=out["allowance"]
        if self.ticks20!=64 or (x[...,0]-x[...,1]).max()>.001:
            raise RuntimeError("Unexpected temporal budget")
        return out


def branch(start,models,settings):
    w=split(start,Shield).configure(models["calibrated"],models["kv"],settings)
    w.advance(64)
    return w.output()


def run_sheet(m,base,entry,view,series,models,settings):
    if tuple(a.frame for a in series)!=(36,40,44,48):
        raise ValueError("Expected four ordered packets through frame 48")
    w=Shield(m,base,entry,view).configure(models["calibrated"],models["kv"],settings)
    w.record=[]
    for frame in series:
        w.advance(frame.frame)
        w.observe(frame)
    w.advance(64)
    return w.output()
