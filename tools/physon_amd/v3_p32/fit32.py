"""Disjoint stages: force/velocity supervision, native-hazard and damage, local QKV refinement."""
import gc
import time

import numpy as np
import torch
from torch.nn import functional as F

import core32 as C
from regions32 import frozen
from heads32 import Elastic,Hazard,EdgeRefiner,convert,event_loss,key_subset
from samples32 import load_set
from training import Step,benchmark

BS=32
STAGES=("elastic","event","refine")
EPOCHS=(12,16,8)
LR=(.002,.002,.001)
MODELS=(Elastic,Hazard,EdgeRefiner)


def extract(data,idx):
    return (data["z"][idx].float(),data["base"][idx].float(),data["dyn"][idx].float(),
            data["extra"][idx].float())


def objective(mesh,x,stage,event=None):
    def fn(model,idx):
        z,base,dyn,extra=extract(x,idx)
        s=x["s"][idx]
        mask=x["alive"][idx]
        if stage==0:
            k=model(mesh,z,base,dyn)
            mag=k*s*mask
            pair=mag[...,None]*x["unit"][idx].float()
            pred=mesh.scatter(pair)
            error=pred-x["force"][idx]
            # At a matched state external terms cancel in the one-step velocity difference.
            vel_delta=error*C.DT*(1-.35*C.DT)
            return 80.*((mag-x["mag"][idx].float()).square()).mean()+60000.*vel_delta.square().mean()
        peak=x["peak"][idx]
        y=x["new"][idx]
        dd=x["damage_inc"][idx].float()
        if stage==1:
            raw=model(mesh,z,base,dyn,extra)
        else:
            with torch.no_grad():
                out=event(mesh,z,base,dyn,extra)
                keys=key_subset(out,s,peak,mask)
            raw=model(mesh,z,base,dyn,extra,out,mask,keys)
            s,peak,y,dd,mask=[t.gather(1,keys) for t in (s,peak,y,dd,mask)]
        return event_loss(raw,s,peak,y,dd,mask)[0]
    return fn


def setup(arm,seed,subset=False):
    assert C.utc_job("audit","audit",42)["status"]=="PASS"
    m=C.Mesh()
    backbone=frozen(arm,seed)
    train,tr=load_set(m,backbone,"fit",4 if subset else None)
    dev,de=load_set(m,backbone,"dev",1 if subset else None)
    return m,train,dev,dict(fit=tr,dev=de)


def batches(n,g,bs=BS):
    return [(ix,) for ix in torch.randperm(n,generator=g,device="cuda").split(bs)]


def profile(seed):
    started=C.now()
    m,tr,dev,info=setup("D",seed,True)
    result={}
    prior=Hazard().cuda().eval().requires_grad_(False)
    for stage,name in enumerate(STAGES):
        torch.manual_seed(seed)
        g=torch.Generator(device="cuda").manual_seed(71*seed)
        order=batches(len(tr["s"]),g)
        def make():
            return MODELS[stage]().cuda()
        score=benchmark(make,objective(m,tr,stage,prior),order,LR[stage],warm=4,reps=12)
        result[name]=score
        print("PROBE",name,score["selected"],score["speedup"],score["graph"]["mean_loss_relative_difference"],flush=True)
    return dict(profile=result,cache=info,seconds=C.now()-started)


@torch.no_grad()
def evaluate(module,fn,n):
    module.eval()
    all_idx=torch.arange(n,device="cuda")
    with torch.amp.autocast("cuda",dtype=torch.bfloat16):
        return float(torch.stack([fn(module,item) for item in all_idx.split(BS)]).mean())


def trial(arm,seed,smoke=False):
    t0=C.now()
    m,tr,dev,info=setup(arm,seed,smoke)
    settings=C.utc_job("bench-r1","benchFit",42)["profile"]
    n=len(tr["s"])
    assert n==(512 if smoke else 4096)
    models={}
    summaries=[]
    for stage,name in enumerate(STAGES):
        torch.manual_seed(seed+1000*(stage+1))
        g=torch.Generator(device="cuda").manual_seed(7100*seed+stage)
        created=C.now()
        module=MODELS[stage]().cuda()
        use_graph=settings[name]["selected"]=="graph"
        loss=objective(m,tr,stage,models.get("event"))
        val=objective(m,dev,stage,models.get("event"))
        step=Step(module,loss,(torch.arange(BS,device="cuda"),),LR[stage],graph=use_graph)
        ne=2 if smoke else EPOCHS[stage]
        best=float("inf")
        times=0.
        trace=[]
        first=None
        for ep in range(ne):
            module.train()
            te=C.now()
            steps=batches(n,g)
            values=torch.empty(len(steps),device="cuda")
            for j,item in enumerate(steps):
                values[j]=step(item,(ep+j/len(steps))/ne)
                if first is None:
                    first=time.time()
            times+=C.now()-te
            avg=float(values.mean())
            valid=evaluate(module,val,len(dev["s"]))
            assert np.isfinite(avg+valid)
            trace.append([ep+1,avg,valid])
            if valid<best:
                best=valid
                best_epoch=ep+1
                best_state=C.cpu_state(module)
            if (ep+1)%4==0 or ep+1==ne:
                print(arm,seed,name,ep+1,round(avg,7),round(valid,7),flush=True)
        del step
        module.load_state_dict(best_state)
        module.requires_grad_(False).eval()
        models[name]=module
        summaries.append(dict(stage=name,params=sum(a.numel() for a in module.parameters()),
                              epochs=ne,bs=BS,updates=ne*len(steps),best_epoch=best_epoch,
                              windows=n*ne,train_s=times,rate=n*ne/times,wall_s=C.now()-created,
                              first_update=first,graph=use_graph,curve=trace))
        gc.collect()
    target=C.S/("work" if smoke else "models")/f"{arm}_{seed}.pt"
    C.store(target,{name:C.cpu_state(net) for name,net in models.items()})
    return dict(arm=arm,seed=seed,smoke=smoke,stages=summaries,cache=info,weights=C.digest(target),
                backbone=C.digest(C.S31/f"models/{arm}_{seed}.pt"),wall_s=C.now()-t0)


def restore(arm,seed,smoke=False):
    folder="work" if smoke else "models"
    p=C.S/f"{folder}/{arm}_{seed}.pt"
    rec=C.utc_job("smoke" if smoke else "fit",("smoke" if smoke else "fit")+arm,seed)
    assert C.digest(p)==rec["weights"]
    state=C.pack(p)
    layers=[]
    for code,cls in zip(STAGES,MODELS):
        head=cls()
        head.load_state_dict(state[code])
        layers.append(head.requires_grad_(False).eval().cuda())
    return (frozen(arm,seed),*layers)


def execute(name,seed):
    if name=="benchFit":
        return profile(seed)
    arm=name[-1]
    assert arm in C.STEMS
    smoke=name.startswith("smoke")
    if not smoke:
        assert C.utc_job("smoke","smoke"+arm,42)["smoke"]
    return trial(arm,seed,smoke)
