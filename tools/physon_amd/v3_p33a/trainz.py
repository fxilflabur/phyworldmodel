"""Matched seed, source, optimizer, supervision and checkpoint selection for all spatial heads."""
import gc
import numpy as np
import torch
import core32 as C
import regions32
from featuresz import data_for
from spatial import Spatial,TYPES,attach
from heads32 import Hazard,EdgeRefiner
from fit32 import EPOCHS,LR,BS,objective,batches,evaluate
from training import Step,benchmark
from datax import restored,parent
from test_spatial import probes


def train_mode():
    # Match parent supervised training. The evaluation routine separately enforces strict FP32.
    torch.use_deterministic_algorithms(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32=True
    regions32.MIXED=True


def checked():
    index=C.read_json(C.RECORDS/"inputs.json")["files"]
    prior=parent()["train_data"]
    assert len(index)==72 and all(k.startswith(("fit_","dev_","cache_fit_","cache_dev_")) and prior[k]==v for k,v in index.items())


def load(m,a,seed,small,matched):
    train_mode()
    checked()
    nets,cfg=restored(a,seed)
    tr,p=data_for(m,nets[0],"fit",4 if small else None,matched)
    dev,q=data_for(m,nets[0],"dev",1 if small else None,matched)
    assert (p["n"],q["n"])==((512,128) if small else (4096,512))
    return tr,dev,nets[2],dict(train=p,dev=q,prior=cfg["fit_hash"])


def head(kind):
    if kind=="F0":
        return Hazard()
    if kind=="A1":
        return EdgeRefiner()
    return Spatial(kind)


def profile(seed):
    started=C.now()
    train_mode()
    m=attach(C.Mesh())
    checks=[probes(m,amp=q) for q in (False,True)]
    tr,dev,event,cache=load(m,"D",seed,True,False)
    tests={}
    for kind in ("A1",*TYPES,"F0"):
        stage=1 if kind=="F0" else 2
        torch.manual_seed(seed+1000*(stage+1))
        g=torch.Generator(device="cuda").manual_seed(7100*seed+stage)
        samples=batches(len(tr["z"]),g)
        tests[kind]=benchmark(lambda:head(kind).cuda(),objective(m,tr,stage,event),samples,LR[stage],warm=4,reps=12)
        print("PROFILE",kind,tests[kind]["selected"],tests[kind]["speedup"],flush=True)
    # Check both observation origins and ensure the frozen training targets are identical.
    z,aligned=data_for(m,restored("D",seed)[0][0],"dev",1,True)
    assert all(torch.equal(v,z[k]) for k,v in dev.items() if k!="z")
    delta=(dev["z"].float()-z["z"].float()).abs().mean()
    assert delta>0 and torch.isfinite(delta)
    return dict(status="PASS",seed=seed,checks=checks,profile=tests,cache=cache,aligned=aligned,
                input_change=float(delta),target_change=0,elapsed_s=C.now()-started,work_units=384*len(tests)*2)


def fit(m,tr,dev,event,kind,seed,graph):
    stage=1 if kind=="F0" else 2
    torch.manual_seed(seed+1000*(stage+1))
    g=torch.Generator(device="cuda").manual_seed(7100*seed+stage)
    loss=objective(m,tr,stage,event)
    valid=objective(m,dev,stage,event)
    started=C.now()
    model=head(kind).cuda()
    step=Step(model,loss,(torch.arange(BS,device=m.device),),LR[stage],graph=graph)
    n=len(tr["z"])
    ne=EPOCHS[stage]
    curve=[]
    best=float("inf")
    elapsed=0.
    for ep in range(ne):
        model.train()
        a=C.now()
        indices=batches(n,g)
        values=torch.empty(len(indices),device=m.device)
        for j,item in enumerate(indices):
            values[j]=step(item,(ep+j/len(indices))/ne)
        elapsed+=C.now()-a
        train_loss=float(values.mean())
        val=evaluate(model,valid,len(dev["z"]))
        assert np.isfinite(train_loss+val)
        curve.append(dict(epoch=ep+1,loss=train_loss,dev=val,train_s=elapsed,wall_s=C.now()-started))
        if val<best:
            best=val
            saved=C.cpu_state(model)
            chosen=ep+1
        if ep==0 or (ep+1)%4==0:
            print("FIT",kind,seed,ep+1,round(train_loss,6),round(val,6),round(elapsed,2),flush=True)
    del step
    params=sum(p.numel() for p in model.parameters())
    assert kind=="F0" or abs(params/6162.-1.)<=.05
    nwork=n*ne
    record=dict(kind=kind,seed=seed,params=params,epochs=ne,batch=BS,updates=nwork//BS,windows=nwork,
                graph=graph,train_s=elapsed,wall_s=C.now()-started,rate=nwork/elapsed,curve=curve,
                chosen=chosen,best=best)
    del model
    gc.collect()
    return record,saved


def train(code,seed):
    # Each card reuses the whole source cache for one arm/seed. F0 is a separate job.
    matched=code=="F"
    a="D" if matched else code
    assert a in ("D","R")
    config=C.utc_job("bench-r1","benchZ",42)
    assert config["status"]=="PASS"
    t=C.now()
    m=attach(C.Mesh())
    tr,dev,event,cache=load(m,a,seed,False,matched)
    kinds=("F0",) if matched else TYPES
    # Rotate order, keeping the initialization and minibatches paired.
    i=(seed-42)%len(kinds)
    results=[]
    weights={}
    for k in kinds[i:]+kinds[:i]:
        result,state=fit(m,tr,dev,event,k,seed,config["profile"][k]["selected"]=="graph")
        results.append(result)
        weights[k]=state
    target=C.S/f"models/{code}_{seed}.pt"
    C.store(target,weights)
    return dict(arm=a,code=code,seed=seed,cache=cache,stages=results,weights=C.digest(target),
                work_units=sum(r["windows"] for r in results),elapsed_s=C.now()-t)
