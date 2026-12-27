"""Concentrate support changes on costly likely missed failures. No test-time labels or new weights."""
import torch
from memory11 import Autonomous
from revision8 import RevisedWorld

GRID=tuple((.5*k,.6,.12) for k in range(1,9))+tuple((.5*k,.9,.06) for k in range(2,6))


class Selective(Autonomous):
    def __init__(self,m,base,entry,view,net,config,static=False):
        self.threshold,self.weight,blend=config
        super().__init__(m,base,entry,view,net,(0.,1.,blend,0.),static=static)

    def update(self,strain):
        super().update(strain)
        original=RevisedWorld.attenuation(self)
        p=self.effective.clamp(.0001,.99)
        logodds=p.log()-(1.-p).log()
        size=(strain.abs()/.055).clamp(.1,4.)
        active=.99*((logodds+size.log()-self.threshold)/.22).sigmoid()
        floor=torch.where(self.q>=.75,.8*original,0.)
        self.effective=torch.maximum(torch.lerp(original,active,self.weight),floor)
        self.updates[-1][:,1]=(self.effective*(self.first>256)).sum(1)


@torch.no_grad()
def run(m,base,entry,view,seq,net,config,static=False):
    if tuple(p.frame for p in seq)!=(36,40,44,48):
        raise ValueError("Incomplete or unexpected measurements")
    w=Selective(m,base,entry,view,net,config,static)
    for packet in seq:
        w.advance(packet.frame)
        w.observe(packet)
    w.advance(64)
    z=w.output()
    z["dynamic"]=torch.stack(w.updates,1)
    return z
