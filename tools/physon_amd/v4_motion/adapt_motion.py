"""Train all learned modules, first on matched snapshots, then autonomous four-step windows."""
import gc
import numpy as np
import torch
import core32 as C
from gate32 import W,R,S,digest,read,success
from controls4 import WS
from train_motion import SEEDS,BS,prepare_mesh,restore_old,adapt_inputs,one_path,episodes,precision,loss_for,objective,Step,make


def train(seed,arm):
    assert seed in SEEDS and not (R/"lock.json").exists()
    success("pilot",1)
    pilot=read(R/"pilot/pilotAll_101.json")["result"]
    assert pilot["status"]=="PASS"
    m=prepare_mesh(C.Mesh())
    start=C.now()
    kind={"fitAll":"all","freeFill":"fill_ste","freeAll":"all_ste"}[arm]
    auto=kind!="all"
    cfg=pilot["methods"]["ste" if auto else "all"]["trial"]
    graph=cfg["selected"]=="graph"
    if auto:
        success("adapt",8)
        parent,prior=one_path(seed,kind.split("_")[0])
        fit,meta=episodes(m,parent,"fit",8)
        dev,valid=episodes(m,parent,"dev",1)
        loss=objective(m,fit,"STE")
        vf=objective(m,dev,"STE")
        lr,epochs,n,b,seedbase=.0001,3,2048,256,63000
    else:
        parent=restore_old(seed)
        prior=digest(WS/f"models/refit_STE_{seed}.pt")
        fit,meta=adapt_inputs("fit")
        dev,valid=adapt_inputs("dev")
        loss=loss_for(m,fit,False)
        vf=loss_for(m,dev,False)
        lr,epochs,n,b,seedbase=.0005,8,4096,512,6500
    precision()
    ready=C.now()
    torch.manual_seed(seed+(62000 if auto else 84000))
    rng=torch.Generator(device=m.device).manual_seed(seed+seedbase)
    net=make(parent)
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==43060
    step=Step(net,loss,(torch.arange(BS,device=m.device),),lr,graph=graph)
    best=float("inf")
    trace=[]
    compute=0.
    for ep in range(epochs):
        net.train()
        tick=C.now()
        idx=torch.randperm(n,generator=rng,device=m.device)
        vals=torch.empty(n//BS,device=m.device)
        for j,ix in enumerate(idx.split(BS)):
            vals[j]=step((ix,),(ep+j*BS/n)/epochs)
        compute+=C.now()-tick
        net.eval()
        with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
            metric=float(torch.stack([vf(net,v) for v in torch.arange(b,device=m.device).split(BS)]).mean())
        avg=float(vals.mean())
        assert np.isfinite(avg+metric)
        if metric<best:
            best=metric
            chosen=ep+1
            snapshot=C.cpu_state(net)
        trace.append(dict(epoch=ep+1,train=avg,dev=metric,elapsed_s=C.now()-ready))
        print("FIT",seed,kind,ep+1,round(avg,7),round(metric,7),flush=True)
    base=C.cpu_state(parent)
    changed=sorted({k.split(".")[0] for k,v in snapshot.items() if not torch.equal(v,base[k])})
    assert changed==sorted(dict(net.named_children()))
    p=S/f"models/{kind}_{seed}.pt"
    C.store(p,snapshot)
    model=dict(name=kind,seed=seed,weights=digest(p),prior=prior,trainable=43060,changed=changed,chosen=chosen,
               best=best,lr=lr,batch=BS,graph=graph,epochs=epochs,windows=n*epochs,history=trace,
               train_s=compute,load_s=ready-start,total_s=C.now()-start,shuffle=seedbase+seed)
    del step,net
    gc.collect()
    return dict(seed=seed,model=model,train_info=meta,dev_info=valid,work_units=epochs*n)
