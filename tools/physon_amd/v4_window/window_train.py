"""Matched short-horizon fine-tuning. Predictions never see teacher state after the start."""
from pathlib import Path
import gc
import os
import torch
import numpy as np
import core32 as C
from gate32 import read,R,S,W,digest
from load4 import timed
from train4 import precision,objective as teacher_loss
from training import Step,benchmark
from physics4 import prepare_mesh
from transformer4 import FullTransformer,FULL
from window_data import parent,window,episodes,take,verify_replay,FT,FS,data,strict
from decide4 import study

LR=.00010
EPOCHS=3
CODES=("MORE","HARD","STE")


def parts(model,m,x,y,kind):
    xyz,vel,live,pred=window(m,model,x,kind)
    v=(vel-y["goal_v"])*140.
    p=(xyz-y["goal_x"])*160.
    # Scale to dimensionless local endpoint errors. Smooth robustness near zero.
    velocity=((1.+v.square()).sqrt()-1.).mean()
    position=((1.+p.square()).sqrt()-1.).mean()
    valid=x["live"]
    align=(pred-y["raw"].float()).square().mean(-1)
    anchor=(align*valid).sum()/valid.sum().clamp_min(1)
    return torch.stack((.70*velocity,.30*position,.02*anchor))


def objective(m,z,kind):
    if kind=="MORE":
        return teacher_loss(m,z,FULL)
    def fn(net,ids):
        x,y=take(z,ids)
        return parts(net,m,x,y,kind).sum()
    return fn


def teacher(split,cap=None):
    assert split in ("fit","dev")
    n=(512 if split=="fit" else 64) if cap is None else cap
    pack=read(FT/"records/packed.json")
    results={}
    tic=C.now()
    for start in range(0,n,16):
        f=FS/f"work/obs_{split}_{start:04d}.pt"
        assert f.name in pack["files"]
        batch=C.pack(f)
        if not results:
            results={k:torch.empty(n,*v.shape[1:],device="cuda",dtype=v.dtype) for k,v in batch.items()}
        for k,v in batch.items():
            results[k][start:start+16].copy_(v)
        del batch
    return results,dict(windows=n*8,seconds=C.now()-tic,bytes=sum(x.numel()*x.element_size() for x in results.values()))


def make(source):
    model=FullTransformer("C").cuda()
    model.load_state_dict(source.state_dict())
    return model


def compare_gradients(m,base,z):
    idx=torch.arange(8,device=m.device)
    x,y=take(z,idx)
    predictions=[]
    grads=[]
    for kind in ("HARD","STE"):
        model=make(base)
        val=parts(model,m,x,y,kind)
        predictions.append(val.detach())
        val.sum().backward()
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters())
        grads.append(torch.cat([t.grad.flatten() for t in model.parameters()]))
    assert torch.equal(*predictions)
    diff=float((grads[0]-grads[1]).abs().max())
    assert diff>0
    return dict(parts=predictions[0].tolist(),equal_forward=True,different_gradients=diff,
                norms=[float(q.norm()) for q in grads])


def pilot(seed):
    strict()
    started=C.now()
    base,prior=parent(seed)
    m=prepare_mesh(C.Mesh())
    d=data("dev",0,16)
    checks=[verify_replay(m,base,d,t) for t in (76,128)]
    del d
    z,sizes=episodes(m,base,"fit",1)
    grad=compare_gradients(m,base,z)
    precision()
    ids=torch.randperm(512,device=m.device,generator=torch.Generator(device=m.device).manual_seed(321))
    trials=[]
    for kind,bs in (("HARD",8),("HARD",16),("STE",8),("STE",16)):
        torch.cuda.empty_cache()
        batches=[(i,) for i in ids[:256].split(bs)]
        profile=benchmark(lambda:make(base),objective(m,z,kind),batches,LR,warm=64//bs,reps=192//bs)
        profile.update(kind=kind,bs=bs)
        trials.append(profile)
        print("STEP",kind,bs,profile["selected"],round(profile[profile["selected"]]["rate"]),
              round(profile[profile["selected"]]["peak_MiB"]),flush=True)
    scores=[]
    for bs in (8,16):
        group=[z for z in trials if z["bs"]==bs]
        fast=all(t["selected"]=="graph" for t in group)
        alg="graph" if fast else "eager"
        scores.append((sum(t[alg]["rate"] for t in group),bs,fast))
    _,bs,graph=max(scores)
    return dict(status="PASS",seed=seed,source=prior,checks=checks,gradients=grad,cache=sizes,
                trials=trials,setting=dict(batch=bs,graph=graph),work_units=len(trials)*2*192,
                elapsed_s=C.now()-started)


def optimize(m,old,seed,kind,tr,dev,bs,capture,stage):
    precision()
    n=4096
    torch.manual_seed(seed+62000)
    rng=torch.Generator(device=m.device).manual_seed(seed+63000)
    net=make(old)
    fn=objective(m,tr,kind)
    valid=objective(m,dev,kind)
    start=C.now()
    step=Step(net,fn,(torch.arange(bs,device=m.device),),LR,graph=capture)
    total=0.
    losses=[]
    best=float("inf")
    for epoch in range(EPOCHS):
        net.train()
        tic=C.now()
        idx=torch.randperm(n,device=m.device,generator=rng)
        values=torch.empty(n//bs,device=m.device)
        for j,ix in enumerate(idx.split(bs)):
            values[j]=step((ix,),(epoch+j*bs/n)/EPOCHS)
        total+=C.now()-tic
        valids=[]
        net.eval()
        with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
            for ix in torch.arange(512,device=m.device).split(bs):
                valids.append(valid(net,ix))
        tr_loss=float(values.mean())
        metric=float(torch.stack(valids).mean())
        assert np.isfinite(tr_loss+metric)
        if metric<best:
            best=metric
            chosen=epoch+1
            snapshot=C.cpu_state(net)
        losses.append(dict(epoch=epoch+1,train=tr_loss,valid=metric,compute=total))
        print("WINDOW",kind,seed,epoch+1,round(tr_loss,6),round(metric,6),flush=True)
    delta=sum(float((snapshot[k]-v.detach().cpu()).square().sum()) for k,v in old.state_dict().items())**.5
    assert delta>0.
    path=S/f"models/{stage}_{kind}_{seed}.pt"
    C.store(path,snapshot)
    del step,net
    gc.collect()
    return dict(kind=kind,batch=bs,epochs=EPOCHS,windows=n*EPOCHS,lr=LR,curve=losses,best=best,chosen=chosen,delta=delta,
                graph=capture,weights=digest(path),compute_s=total,wall_s=C.now()-start,rate=n*EPOCHS/total,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


def train(stage,seed):
    assert not (R/"frozen.json").exists()
    setting=read(R/"pilot/pilotW_201.json")["result"]
    assert setting["status"]=="PASS"
    if stage=="adapt":
        assert 201<=seed<=204
        codes=CODES
    else:
        assert stage=="refit" and 101<=seed<=116
        codes=(read(R/"choose.json")["champion"],)
    t0=C.now()
    m=prepare_mesh(C.Mesh())
    model,prior=parent(seed)
    scores=[]
    logs={}
    if "MORE" in codes:
        train_set,logs["prior_fit"]=teacher("fit")
        dev,logs["prior_dev"]=teacher("dev")
        scores.append(optimize(m,model,seed,"MORE",train_set,dev,16,True,stage))
        del train_set,dev
        gc.collect()
        torch.cuda.empty_cache()
    if any(k in codes for k in ("HARD","STE")):
        train_set,logs["fit"]=episodes(m,model,"fit",8)
        dev,logs["dev"]=episodes(m,model,"dev",1)
        cfg=setting["setting"]
        for kind in (("HARD","STE") if seed%2 else ("STE","HARD")):
            if kind in codes:
                scores.append(optimize(m,model,seed,kind,train_set,dev,cfg["batch"],cfg["graph"],stage))
    return dict(seed=seed,phase=stage,prior=prior,runs=scores,cache=logs,
                work_units=sum(q["windows"] for q in scores),elapsed_s=C.now()-t0)


def reload_window(kind,seed,stage):
    rec=read(R/stage/f"{stage}_{seed}.json")["result"]
    data=next(t for t in rec["runs"] if t["kind"]==kind)
    f=S/f"models/{stage}_{kind}_{seed}.pt"
    assert digest(f)==data["weights"]
    model=FullTransformer("C")
    model.load_state_dict(C.pack(f))
    return model.eval().requires_grad_(False).cuda(),FULL,data


@torch.no_grad()
def evaluate(kind,seed,graph):
    return study(kind,seed,"adapt" if seed>=201 else "refit",loader=reload_window)
