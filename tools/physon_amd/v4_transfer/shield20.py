"""Live-incident multi-horizon risk. The baseline is evaluated from the same stopped state."""
from copy import copy
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import Temporal,Residual
from support17 import BudgetTrace,incident,gather
from revision8 import RevisedWorld
from memory11 import CLOCK


class Calibrated(nn.Module):
    """Time attention on state and observations, and masked attention over each end's neighbors."""
    def __init__(self):
        super().__init__()
        self.time=Temporal(20,32,4)
        self.obs=Temporal(12,32,4)
        self.query=nn.Linear(64,32)
        self.near=nn.Linear(14,32)
        self.q=nn.Linear(32,32)
        self.kv=nn.Linear(32,64)
        self.norm=nn.LayerNorm(32)
        self.post=Residual(32)
        self.out=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,4))

    def forward(self,local,measured,neighbors,mask):
        b,e=local.shape[:2]
        q=self.query(torch.cat((self.time(local),self.obs(measured)),2))
        tokens=torch.cat((q[:,:,None],self.near(neighbors)),2)
        key,val=self.kv(self.norm(tokens)).view(b,e,7,2,4,8).unbind(-3)
        ask=self.q(self.norm(q)).reshape(b,e,1,4,8)
        score=(ask*key).float().sum(-1)*.35355339
        score=torch.cat((score[:,:,:1],score[:,:,1:].masked_fill(~mask[...,None],-1.e6)),2)
        read=(score.softmax(2)[...,None]*val.float()).sum(2).flatten(2)
        return self.out(self.post(q,read.to(q.dtype))).float()


def risk_loss(d):
    def loss(net,ix):
        z=net(d["local"][ix].float(),d["readings"][ix].float(),d["neighbors"][ix].float(),d["mask"][ix])
        bce=F.binary_cross_entropy_with_logits(z,d["target"][ix],reduction="none")
        live=d["live"][ix].float()
        return ((bce[...,0]+.6*bce[...,1]+.8*bce[...,2]+.22*bce[...,3])*live).sum()/live.sum().clamp_min(1.)
    return loss


class Tutor(BudgetTrace):
    # Training samples are selected with public geometry and predicted stress alone.
    def update(self,strain):
        super().update(strain)
        z=self.memory[:,:,-1]
        m=self.m
        live=self.first>256
        near,ok=incident(m,z,live)
        random=torch.rand(live.shape,device=z.device,generator=self.generator)
        # Independent random and high-load samples without replacement.
        idx=random.topk(128,dim=1).indices
        preference=(z[...,0].abs()+.60*z[...,2].abs()+self.q*.12)*(.5+random)
        preference.masked_fill_(~live,-10.)
        preference.scatter_(1,idx,-100.)
        ix=torch.cat((idx,preference.topk(128,dim=1).indices),1)
        bs=torch.arange(len(z),device=z.device)[:,None]
        n,mask=gather(m,z,live,near,ok,ix)
        self.samples.append(dict(local=self.memory[bs,ix].half(),readings=self.measures[bs,ix].half(),
                                 neighbors=n.half(),mask=mask,live=live[bs,ix],id=ix))


def training_sheet(part,index,g,j,seed):
    from parents20 import baseline_model,prior_view,packets
    from sheets20 import sheet
    d=sheet(g,j*64)
    m,base,entry,nets=baseline_model("P",seed)
    all_rows=[]
    n=0
    for links in (False,True):
        public=prior_view(d)
        seq=packets(m,d,links)
        # Expose both LATCH-like and redistributed trajectories to the new predictor.
        setting=(2.,.71,float(j%2),0.)
        w=Tutor(m,base,entry,public,nets["kv"],setting)
        w.generator=torch.Generator(device="cuda").manual_seed(490000+index*31+int(links))
        w.record=[]
        for frame in seq:
            w.advance(frame.frame)
            w.observe(frame)
        w.advance(64)
        assert not w.output()["violations"].any() and len(w.samples)==len(CLOCK)
        for f,row in zip(CLOCK,w.samples):
            label=d["first"].gather(1,row.pop("id"))
            row["target"]=torch.stack([label<=x for x in (4*f,4*f+4,4*f+7,255)],2).float()
            n+=int(row["live"].sum())
            all_rows.append(row)
        del w
    return {k:torch.cat([a[k] for a in all_rows]) for k in all_rows[0]},dict(source=g,conditions=2,inputs=64,
                 live_examples=n,edges_per_replay=256,clock=list(CLOCK),setting=setting)
