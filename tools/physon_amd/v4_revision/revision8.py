"""Evidence-based correction. No change to known failures or physical transition weights."""
import torch
from state8 import ConfidenceWorld,WORK


class RevisedWorld(ConfidenceWorld):
    def __init__(self,m,base,entry,view,setting,latch=True):
        odds,blend=setting
        if odds<=0. or not 0<=blend<=.65:
            raise ValueError("Invalid correction parameters")
        self.odds=odds
        self.latch=latch
        super().__init__(m,base,entry[0],*view,"ENERGY",entry[2],(.0,blend))

    def attenuation(self):
        q=self.q
        return .99*q.square()/(q.square()+self.odds*(1.-q).square())

    def observe(self,packet):
        old=self.q
        previous=self.attenuation()
        rigid=self.oldk
        recovered=self.ledger["recovered_u"].clone()
        super().observe(packet)
        if not self.latch:
            return
        f,born,request=self.crossings[-1]
        accepted=request&((packet.known&~packet.broken)|(self.q<.15))
        refused=request&~accepted
        self.q=torch.where(refused,old,self.q)
        self.pending=self.pending|refused
        assert not (self.pending&(self.first<=256)).any()
        self.crossings[-1]=(f,born,accepted)
        self.ledger["retracted"]-=refused.sum(1)
        self.ledger["pending"]=self.pending.sum(1).double()
        st=self.m.geometry(self.x)[0]
        dk=rigid*(previous-self.attenuation()).clamp_min(0.)/(1.-previous).clamp_min(.01)
        self.ledger["recovered_u"]=recovered+self.energy(st,dk,accepted)
        self.anchors[f]=(self.q.clone(),self.pending.clone(),self.first.clone())


@torch.no_grad()
def advance(m,base,entry,view,series,setting,latch=True,stop=64):
    w=RevisedWorld(m,base,entry,view,setting,latch)
    for item in series:
        w.advance(item.frame)
        w.observe(item)
    if w.frame<stop:
        w.advance(stop)
    return w.output()
