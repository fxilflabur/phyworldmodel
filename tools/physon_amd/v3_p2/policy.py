"""Budget-conditioned selector. At inference its only learned input is the initial AP embedding."""
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import (S,W,H,CENTER,EVAL,SPLITS,RATES,LABELS,k_counts,pack,read_json,save_json,now,cpu_state,digest)
import fine
from training import Step,benchmark

BS=96
EPOCHS=96
LR=.0025


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(96))
        self.register_buffer("std",torch.ones(96))
        self.backbone=nn.Sequential(nn.Linear(96,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU())
        self.point=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))
        self.head=nn.Sequential(nn.Linear(96+96+1,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        self.aux=nn.Linear(96,3)

    def forward(self,h,budget):
        x=((h-self.mean)/self.std).clamp(-8.,8.)
        z=self.backbone(x)
        avg=z.mean(1,keepdim=True)
        q=torch.cat((z,(z-avg),budget.reshape(-1,1,1).expand(-1,36,1).to(z.dtype)),dim=-1)
        logits=self.head(q).float().squeeze(-1)
        return logits,self.point(x).float().squeeze(-1),self.aux(z).float()


def block_metrics(logit,y,active,c):
    calibrated=logit.float()*c["scale"]+c["bias"]
    bce=F.binary_cross_entropy_with_logits(calibrated,y.float(),reduction="none")
    entropy=F.softplus(calibrated)-calibrated*torch.sigmoid(calibrated)
    pred=calibrated>=c["threshold"]
    return torch.stack([(pred & y & active).sum(-1),(pred & ~y & active).sum(-1),
                        (~pred & y & active).sum(-1),active.sum(-1),
                        (bce*active).sum(-1),(entropy*active).sum(-1)],dim=-1).view(-1,36,6)


@torch.no_grad()
def examples(model,calibration,p,par,split,h):
    center=torch.where(p["center_bond_mask"])[0].cuda()
    d=fine.materialize(p,par,split,h)
    active,y,base=fine.center_data(d,center)
    lg=fine.logits(model,d,center)
    m0=block_metrics(base,y,active,calibration["base"])
    m1=block_metrics(lg,y,active,calibration["fine"])
    n=(SPLITS[split][1]-SPLITS[split][0])*8
    assert m0.size(0)==n and torch.equal(m0[...,3],m1[...,3])
    # Cached block losses provide training supervision only. At test they are confined to scoring.
    return d["ctx"].view(n,36,96),m0,m1


def targets(b,f):
    gain=b[...,4]-f[...,4]
    # Additional supervision for costly misses, base uncertainty and break intensity.
    base_error=b[...,1]+b[...,2]
    gains_in_errors=base_error-f[...,1]-f[...,2]
    counts=b[...,0]+b[...,2]
    aux=torch.stack((torch.asinh(gain),torch.log1p(b[...,4]),torch.log1p(counts)),dim=-1)
    return gain,gains_in_errors,aux


def soft_gate(logits,count,temp=.42):
    # The detached threshold defines the budget level set. Differentiate its implicit solution.
    x=logits.float().clamp(-12,12)
    with torch.no_grad():
        lower=x.amin(1,keepdim=True)-10.
        upper=x.amax(1,keepdim=True)+10.
        for _ in range(14):
            mid=.5*(lower+upper)
            above=torch.sigmoid((x-mid)/temp).sum(1,keepdim=True)>count
            lower=torch.where(above,mid,lower)
            upper=torch.where(above,upper,mid)
        bound=(lower+upper)*.5
        m=torch.sigmoid((x-bound)/temp)
        w=m*(1-m)
        w=w/w.sum(1,keepdim=True).clamp_min(1.e-6)
    offset=((x-x.detach())*w).sum(1,keepdim=True)
    return torch.sigmoid((x-bound-offset)/temp)


def make_training(tr):
    x,b,f=tr
    gain,delta_err,aux=targets(b,f)
    def make():
        net=Router().cuda()
        net.mean.copy_(x.mean((0,1)))
        net.std.copy_(x.std((0,1)).clamp_min(.02))
        return net
    def loss(net,idx,k):
        logits,point,reg=net(x[idx],k/36.)
        g=gain[idx]
        selected=soft_gate(logits,k)
        # Negative gain is preserved. With fixed K, base NLL is constant.
        utility=g+.17*delta_err[idx]
        utility=utility/(utility.abs().mean(1,keepdim=True)+.25)
        regret=-(selected*utility).mean()
        budget_loss=(torch.sigmoid(logits).mean(1)-k.flatten()/36.).square().mean()
        aux_loss=F.smooth_l1_loss(reg,aux[idx])
        simple=F.smooth_l1_loss(point,aux[idx,:,0])
        # Guard against saturated scores. Regress the gain on a separate head for diagnosis.
        return regret+.25*budget_loss+.12*aux_loss+simple+.001*logits.square().mean()
    return make,loss


def batches(g,repeats):
    arms=torch.tensor([4.,7.,8.,12.,18.,27.],device="cuda")
    out=[]
    for _ in range(repeats):
        idx=torch.randperm(864,device="cuda",generator=g)
        budgets=arms[torch.randint(6,(864,1),device="cuda",generator=g)]
        out.extend(list(zip(idx.split(BS),budgets.split(BS))))
    return out


def select(scores,k):
    # k depends on round-robin budget rounding only, independent of the scene contents.
    order=torch.argsort(scores,dim=1,descending=True,stable=True)
    ranks=torch.empty_like(order)
    ranks.scatter_(1,order,torch.arange(36,device=scores.device).expand_as(order))
    return ranks<k.view(-1,1)


@torch.no_grad()
def dev_score(net,dev):
    x,b,f=dev
    gains=b[...,4]-f[...,4]
    scores=[]
    for rate in [0.2,1/3,.5]:
        k=torch.as_tensor(k_counts(len(x),rate),device=x.device)
        z=net(x,k/36.)[0]
        selected=select(z,k)
        scores.append((selected*gains).sum()/b[...,3].sum())
    return float(torch.stack(scores).mean())


def execute(arm,seed,graph):
    start=now()
    net,par=fine.setup_data()
    h=fine.load_context(seed)
    fc,c=fine.fitted("FC",seed,net)
    tr=examples(fc,c,net,par,"policy",h)
    g=torch.Generator(device="cuda").manual_seed(seed*991)
    make,loss=make_training(tr)
    if arm=="pbench":
        return benchmark(make,loss,batches(g,6),LR,warm=8,reps=36)
    dev=examples(fc,c,net,par,"dev",h)
    made=now()
    router=make()
    use_graph="policy" in graph.split("+")
    step=Step(router,loss,(torch.arange(BS,device="cuda"),torch.full((BS,1),12.,device="cuda")),LR,graph=use_graph)
    t=now()
    trace=[]
    history=[]
    best=-float("inf")
    train_s=0.
    for ep in range(EPOCHS):
        start_ep=now()
        router.train()
        items=batches(g,1)
        ls=torch.empty(len(items),device="cuda")
        for j,item in enumerate(items):
            ls[j]=step(item,(ep+j/len(items))/EPOCHS)
        trace.append(float(ls.mean()))
        train_s+=now()-start_ep
        assert np.isfinite(trace[-1])
        if (ep+1)%4==0:
            router.eval()
            score=dev_score(router,dev)
            history.append([ep+1,score])
            if score>best:
                best=score
                best_state=cpu_state(router)
                best_ep=ep+1
    dest=S/"models"/f"policy_{seed}.pt"
    torch.save(best_state,dest)
    return dict(arm=arm,seed=seed,params=sum(p.numel() for p in router.parameters()),epochs=EPOCHS,
                batch=BS,train_examples=864*EPOCHS,prep_s=made-start,capture_s=t-made,graph=use_graph,train_s=train_s,
                effective_per_s=864*EPOCHS/train_s,best_epoch=best_ep,dev_history=history,losses=trace,
                weights_sha=digest(dest),wall_s=now()-start)


def fitted(seed):
    net=Router()
    net.load_state_dict(pack(S/"models"/f"policy_{seed}.pt"))
    return net.cuda().eval()
