"""Cheap center-only edge predictor and a new selector, fit without seeing either panel."""
import time
import math

import numpy as np
import torch
from torch import nn

from common import W,S,SEEDS,read_json,save_json,pack,now,digest,cpu_state
from downstream import E
import fine
import policy
from models_p1_fine import _coupled_outputs,survival_coupled_loss,survival_prob_and_logit
from training import Step,benchmark


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale",torch.tensor([1.,1.,3.,60.,1.,.15,25.,45.,25.,50.,3.,150.,150.,1.,8.,1.,1.,1.,1.,1.]))
        self.net=nn.Sequential(nn.Linear(20,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),
                               nn.Linear(64,64),nn.SiLU(),nn.Linear(64,5))

    def forward(self,ex):
        output=self.net((ex*self.scale).clamp(-10,10))
        return _coupled_outputs(ex[...,5],ex[...,3],output[...,:4],output[...,4])

    def logits(self,ex):
        return survival_prob_and_logit(self(ex)[0])[1]


def make():
    return Tiny().cuda()


def fine_batch(p,par,split):
    src=fine.source(p,split)
    ex=src["ex"].cuda()
    ys=src["ystep"].cuda()
    if split!="fit":
        cm=torch.where(p["center_bond_mask"])[0].cuda()
        ex,ys=ex[:,cm],ys[:,cm]
    ex[:,:,5]=(ex[:,:,2].float()*(par["slope"]/5.)+par["bias"]).clamp(-30.,30.).half()
    if split=="fit":
        return ex,ys,src["yd"].cuda()
    return ex,ys>0,ex[:,:,0]>.5


def train_loss(train):
    x,ys,yd=train
    def obj(net,idx):
        ex=x[idx].float()
        hl,d,i=net(ex)
        return survival_coupled_loss(hl,d,i,ys[idx],yd[idx].float(),ex[...,0]>.5)[0]
    return obj


def batches(g):
    return [(idx,) for idx in torch.randperm(608*48,device="cuda",generator=g).split(128)]


@torch.no_grad()
def logits(net,ex):
    with torch.amp.autocast("cuda",dtype=torch.bfloat16):
        return torch.cat([net.logits(a.float()) for a in ex.split(2048)])


def train(arm,seed,graph):
    begin=now()
    p,par=fine.setup_data()
    obj=train_loss(fine_batch(p,par,"fit"))
    g=torch.Generator(device="cuda").manual_seed(997*seed+13)
    if arm=="tbench":
        return benchmark(make,obj,batches(g),.001,warm=10,reps=56)
    net=make()
    step=Step(net,obj,(torch.arange(128,device="cuda"),),.001,graph=graph)
    ex,y,m=fine_batch(p,par,"dev")
    yy=y[m].cpu().numpy()
    t0=now()
    best=-1.
    hist=[]
    trace=[]
    train_s=0.
    for ep in range(18):
        net.train()
        te=now()
        seq=batches(g)
        losses=torch.empty(len(seq),device="cuda")
        for i,b in enumerate(seq):
            losses[i]=step(b,(ep+i/len(seq))/18)
        train_s+=now()-te
        trace.append(float(losses.mean()))
        assert np.isfinite(trace[-1])
        if (ep+1)%3==0:
            net.eval()
            pr=fine.stats(yy,logits(net,ex)[m].cpu().numpy())["pr"]
            hist.append([ep+1,pr])
            if pr>best:
                best=pr
                state=cpu_state(net)
                best_ep=ep+1
    net.load_state_dict(state)
    net.eval()
    ex,y,m=fine_batch(p,par,"cal")
    cal=fine.calibrate(y[m].cpu().numpy(),logits(net,ex)[m].cpu().numpy())
    dest=E/"models"/f"tiny_{seed}.pt"
    assert not dest.exists()
    torch.save(state,dest)
    save_json(dest.with_suffix(".json"),cal)
    return dict(seed=seed,setup_s=t0-begin,wall_s=now()-begin,train_s=train_s,train_examples=608*48*18,
                rate=608*48*18/train_s,batch=128,epochs=18,graph=graph,losses=trace,dev=hist,best_epoch=best_ep,
                params=sum(p.numel() for p in net.parameters()),weights_sha=digest(dest),calibration=cal)


def fitted(seed):
    path=E/"models"/f"tiny_{seed}.pt"
    net=Tiny()
    net.load_state_dict(pack(path))
    return net.cuda().eval(),read_json(path.with_suffix(".json"))


def router_train(arm,seed,graph):
    start=now()
    p,par=fine.setup_data()
    ctx=fine.load_context(seed)
    fc,cal=fine.fitted("FC",seed,p)
    tiny,c=fitted(seed)
    def examples(sp):
        h,_,high=policy.examples(fc,cal,p,par,sp,ctx)
        x,y,m=fine_batch(p,par,sp)
        low=policy.block_metrics(logits(tiny,x),y,m,c)
        return h,low,high
    tr=examples("policy")
    make_net,obj=policy.make_training(tr)
    g=torch.Generator(device="cuda").manual_seed(seed*991)
    if arm=="rbench":
        return benchmark(make_net,obj,policy.batches(g,6),policy.LR,warm=8,reps=36)
    dev=examples("dev")
    torch.manual_seed(seed)
    router=make_net()
    step=Step(router,obj,(torch.arange(policy.BS,device="cuda"),torch.full((policy.BS,1),12.,device="cuda")),
              policy.LR,graph=graph)
    best=-float("inf")
    hist=[]
    trace=[]
    t0=now()
    for ep in range(policy.EPOCHS):
        router.train()
        seq=policy.batches(g,1)
        values=torch.empty(len(seq),device="cuda")
        for i,b in enumerate(seq):
            values[i]=step(b,(ep+i/len(seq))/policy.EPOCHS)
        trace.append(float(values.mean()))
        assert np.isfinite(trace[-1])
        if (ep+1)%4==0:
            router.eval()
            score=policy.dev_score(router,dev)
            hist.append([ep+1,score])
            if score>best:
                best=score
                state=cpu_state(router)
                best_ep=ep+1
    dest=E/"models"/f"newpolicy_{seed}.pt"
    assert not dest.exists()
    torch.save(state,dest)
    return dict(seed=seed,setup_s=t0-start,training_and_dev_s=now()-t0,wall_s=now()-start,train_examples=864*policy.EPOCHS,
                batch=policy.BS,epochs=policy.EPOCHS,graph=graph,dev=hist,best_epoch=best_ep,losses=trace,
                params=sum(p.numel() for p in router.parameters()),weights_sha=digest(dest))


def execute(arm,seed,graph):
    if arm in ("tbench","tiny"):
        return train(arm,seed,"tiny" in graph.split("+"))
    return router_train(arm,seed,"newpolicy" in graph.split("+"))
