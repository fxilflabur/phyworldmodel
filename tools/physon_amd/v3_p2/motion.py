"""Local node displacements for each 4x4 center, conditioned on predicted coarse evolution."""
import time
import numpy as np
import torch
from torch import nn
from common import (W,S,H,CENTER,pack,now,cpu_state,digest,read_json)
from training import Step,benchmark

BATCH=2432
N=608*8*36
EPOCHS=32
LR=.002


class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.Linear(96+8,64),nn.SiLU(),nn.Linear(64,32))
        self.local=nn.Sequential(nn.Linear(8,64),nn.SiLU(),nn.Linear(64,32))
        self.combine=nn.Sequential(nn.Linear(96,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,8))

    def forward(self,x,h,d,mode):
        z=self.local(x)
        if mode=="local":
            h=torch.zeros_like(h)
            d=torch.zeros_like(d)
        c=self.context(torch.cat((h,d.flatten(1)),dim=1))
        features=torch.cat((z,z.mean(1,keepdim=True).expand_as(z),c[:,None].expand_as(z)),dim=-1)
        return self.combine(features).float().view(-1,16,4,2).transpose(1,2)


def model():
    return Motion().cuda()


def inputs(seed,split):
    a,b=split
    co=pack(S/"data/coarse.pt")
    p=pack(S/"work"/f"context_{seed}.pt")
    x=co["local"][a:b].reshape(-1,16,8).cuda()
    d=p["disp"][a:b][:,:,list(CENTER)].reshape(-1,4,2).cuda()
    h=p["context"][a:b][:,:,list(CENTER)].reshape(-1,96).cuda()
    y=co["target"][a:b].reshape(-1,4,16,2).cuda()
    scale=torch.tensor([.0012,.0049,.009,.014],device="cuda").view(1,4,1)
    return x,h,d/scale,y/scale[:,:,None],scale


def loss_fn(data,mode):
    x,h,d,y,_=data
    def fn(net,idx):
        pred=net(x[idx],h[idx],d[idx],mode)
        cost=(pred-y[idx]).square().mean()
        if mode=="soft":
            cost=cost+2.*(pred.mean(2)-d[idx]).square().mean()
        return cost
    return fn


def batches(g):
    return [(idx,) for idx in torch.randperm(N,device="cuda",generator=g).split(BATCH)]


@torch.no_grad()
def predict(net,data,mode):
    x,h,d,y,scale=data
    net.eval()
    pred=[]
    for i in range(0,len(x),BATCH):
        sl=slice(i,i+BATCH)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            pred.append(net(x[sl],h[sl],d[sl],mode))
    return torch.cat(pred)*scale[:,:,None],y*scale[:,:,None],d*scale


def train(seed,mode,d,dev,graph):
    torch.manual_seed(seed)
    g=torch.Generator(device="cuda").manual_seed(17*seed)
    net=model()
    start=now()
    step=Step(net,loss_fn(d,mode),(torch.arange(BATCH,device="cuda"),),LR,graph=graph)
    trace=[]
    val=[]
    best=float("inf")
    wall=0.
    for ep in range(EPOCHS):
        t0=now()
        net.train()
        steps=batches(g)
        losses=torch.empty(len(steps),device="cuda")
        for i,args in enumerate(steps):
            losses[i]=step(args,(ep+i/len(steps))/EPOCHS)
        trace.append(float(losses.mean()))
        wall+=now()-t0
        assert np.isfinite(trace[-1])
        if (ep+1)%4==0:
            pred,ref,parent=predict(net,dev,mode)
            err=float(torch.linalg.vector_norm(pred-ref,dim=-1).mean())
            val.append([ep+1,err])
            if err<best:
                best=err
                state=cpu_state(net)
                best_ep=ep+1
    path=S/"models"/f"motion_{mode}_{seed}.pt"
    torch.save(state,path)
    return dict(arm=mode,seed=seed,params=sum(p.numel() for p in net.parameters()),
                batch=BATCH,train_examples=N*EPOCHS,graph=graph,train_s=wall,wall_s=now()-start,
                effective_per_s=N*EPOCHS/wall,best_epoch=best_ep,dev_history=val,
                weights_sha=digest(path),losses=trace)


def execute(arm,seed,graph):
    base=inputs(seed,(0,608))
    if arm=="mbench":
        g=torch.Generator(device="cuda").manual_seed(17*seed)
        return benchmark(model,loss_fn(base,"soft"),batches(g),LR,warm=8,reps=40)
    dev=inputs(seed,(716,793))
    return {m:train(seed,m,base,dev,"motion" in graph.split("+")) for m in ["local","context","soft"]}


@torch.no_grad()
def score(seed):
    x=inputs(seed,(870,1024))
    net=model()
    results={}
    for mode in ("local","context","soft"):
        net.load_state_dict(pack(S/"models"/f"motion_{mode}_{seed}.pt"))
        pred,ref,parent=predict(net,x,mode)
        if mode=="local":
            const=parent[:,:,None,:].expand_as(pred)
            # Keep current sub-block shape in the affine reference, with parent displacement.
            variants=dict(constant=const,local=pred)
        else:
            variants={mode:pred}
        if mode=="soft":
            variants["coupled"]=pred+(parent-pred.mean(2))[:,:,None,:]
        for k,v in variants.items():
            node=torch.linalg.vector_norm(v-ref,dim=-1).mean(-1)
            avg=torch.linalg.vector_norm(v.mean(2)-ref.mean(2),dim=-1)
            incons=torch.linalg.vector_norm(v.mean(2)-parent,dim=-1)
            results[k]=torch.stack((node,avg,incons),dim=-1).view(154,8,36,4,3).cpu().numpy()
    assert np.max(np.abs(results["constant"][...,1]-results["coupled"][...,1]))<1e-6
    assert np.max(results["coupled"][...,2])<1e-6
    np.savez_compressed(S/"stats"/f"motion_{seed}.npz",**{k:v.mean(2) for k,v in results.items()})
    return {k:v.mean((0,1,2)).tolist() for k,v in results.items()}
