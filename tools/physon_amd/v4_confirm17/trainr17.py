"""Same capacity and schedule for the inverse model. Independent causal gate."""
import gc
import torch
import numpy as np
from torch.nn import functional as F
from gate32 import S,R,read,digest
from origin17 import C,SEEDS
from train4 import precision
from training import Step,benchmark
import train17
from shared17 import dataset
from trust17 import Trust

LR={15:.0016,16:.0018}
EPOCHS={15:12,16:44}
BATCHES={15:(64,128,256),16:(32,64,128)}
PATHS={15:("trust",),16:("aug",)}


def make(stage,seed,mode):
    assert mode in PATHS[stage]
    if stage==16:
        return train17.make(16,seed,"field")
    torch.manual_seed(287200+seed)
    return Trust().cuda()


def size(stage,d):
    return len(next(iter(d.values())))


def objective(stage,d):
    def confidence(net,idx):
        return F.binary_cross_entropy_with_logits(net(d["signal"][idx]),d["target"][idx])
    return confidence if stage==15 else train17.objective(stage,d)


def filename(stage,seed,mode):
    return f"r{stage}_{mode}_{seed}.pt"


def load(stage,seed,mode=None,seal=False):
    mode=mode or PATHS[stage][0]
    f=S/"models"/filename(stage,seed,mode)
    if seal:
        mark=read(R/"lock.json")["weights"][f.name]
    else:
        mark=read(R/f"fit/fit{stage}_{seed}.json")["result"]["models"][mode]["sha"]
    assert digest(f)==mark
    obj=make(stage,seed,mode)
    obj.load_state_dict(C.pack(f),strict=True)
    return obj.eval().requires_grad_(False)


def pilot(stage):
    assert not (R/"lock.json").exists()
    precision()
    start=C.now()
    data=dataset(stage,False)
    n=size(stage,data)
    mode=PATHS[stage][0]
    indices=torch.randperm(n,device="cuda",generator=torch.Generator(device="cuda").manual_seed(277420))
    trials=[]
    for bs in BATCHES[stage]:
        assert n%bs==0
        blocks=[(i,) for i in indices.split(bs)]
        out=benchmark(lambda:make(stage,101,mode),objective(stage,data),blocks,LR[stage],warm=4,reps=16)
        trials.append(out)
        print("PROFILE",stage,bs,out["selected"],round(out[out["selected"]]["rate"],2),flush=True)
        gc.collect()
    best=max(trials,key=lambda z:z[z["selected"]]["rate"])
    return dict(stage=stage,n=n,mode=mode,probes=trials,selected=best["selected"],batch=best["eager"]["batch"],
                work_units=sum(2*q["eager"]["examples"] for q in trials),elapsed_s=C.now()-start)


def fit(name,seed):
    stage=int(name[-2:])
    assert seed in SEEDS and not (R/"lock.json").exists()
    info=read(R/f"pilot/pilot{stage}_101.json")["result"]
    precision()
    start=C.now()
    train=dataset(stage)
    val=dataset(stage,True)
    batch=info["batch"]
    graph=info["selected"]=="graph"
    n=size(stage,train)
    dev=size(stage,val)
    assert n%batch==dev%batch==0 and n==info["n"]
    read_s=C.now()-start
    epochs=EPOCHS[stage]
    log={}
    for arm in PATHS[stage]:
        net=make(stage,seed,arm)
        rng=torch.Generator(device="cuda").manual_seed(287100+seed)
        step=Step(net,objective(stage,train),(torch.arange(batch,device="cuda"),),LR[stage],graph=graph)
        validate=objective(stage,val)
        curve=[]
        best=float("inf")
        compute=0.
        for e in range(epochs):
            net.train()
            values=torch.empty(n//batch,device="cuda")
            before=C.now()
            for i,ids in enumerate(torch.randperm(n,device="cuda",generator=rng).split(batch)):
                values[i]=step((ids,),(e+i*batch/n)/epochs)
            compute+=C.now()-before
            net.eval()
            with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
                metric=float(torch.stack([validate(net,v) for v in torch.arange(dev,device="cuda").split(batch)]).mean())
            avg=float(values.mean())
            assert np.isfinite(metric+avg)
            curve.append([avg,metric])
            if metric<best:
                selected=e+1
                best=metric
                snapshot=C.cpu_state(net)
        f=S/"models"/filename(stage,seed,arm)
        C.store(f,snapshot)
        log[arm]=dict(epochs=epochs,choice=selected,best=best,loss=curve,rate=n*epochs/compute,compute=compute,
                      params=sum(p.numel() for p in net.parameters()),name=f.name,sha=digest(f))
        print("TRAINED",stage,arm,seed,selected,round(best,6),round(compute,2),flush=True)
        del net,step
        gc.collect()
    return dict(stage=stage,seed=seed,fit=n,dev=dev,graph=graph,batch=batch,lr=LR[stage],models=log,
                work_units=n*epochs*len(log),read_s=read_s,wall_s=C.now()-start)
