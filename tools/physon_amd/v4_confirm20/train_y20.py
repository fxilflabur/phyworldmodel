"""Identical CUDA benchmark and checkpoint rules on the second study's own caches."""
import torch
import numpy as np
from gate32 import R,S,read,digest
from import20 import C,SEEDS
from train4 import precision
from training import Step,benchmark
from generate_r20 import dataset,SHAPES
from deadline18 import Terminal,train_loss
from refine19 import Correction,objective as physical_loss

LR=dict(A=.0011,B=.0014)
EPOCHS=dict(A=22,B=42)
BATCHES=dict(A=(32,64,128),B=(32,64,128))


def make(part,seed):
    torch.manual_seed(497200+100*ord(part)+seed)
    return (Terminal if part=="A" else Correction)().cuda()


def size(d):
    return len(next(iter(d.values())))


def objective(part,d):
    return train_loss(d) if part=="A" else physical_loss(d,SHAPES)


def filename(part,seed):
    return f"final{part}_{seed}.pt"


def load(part,seed,sealed=False):
    f=S/"models"/filename(part,seed)
    phase="fit"
    h=read(R/"lock.json")["weights"][f.name] if sealed else read(R/phase/f"fit{part}_{seed}.json")["result"]["sha"]
    assert digest(f)==h
    model=make(part,seed)
    model.load_state_dict(C.pack(f),strict=True)
    return model.eval().requires_grad_(False)


def pilot(part):
    assert not (R/"lock.json").exists()
    precision()
    t=C.now()
    data=dataset(part)
    n=size(data)
    idx=torch.randperm(n,device="cuda",generator=torch.Generator(device="cuda").manual_seed(289905))
    trials=[]
    for bs in BATCHES[part]:
        assert n%bs==0 and n>=bs*20
        batches=[(i,) for i in idx.split(bs)]
        r=benchmark(lambda:make(part,101),objective(part,data),batches,LR[part],warm=4,reps=16)
        trials.append(r)
        print("PILOT",part,bs,r["selected"],round(r[r["selected"]]["rate"]),flush=True)
        torch.cuda.empty_cache()
    best=max(trials,key=lambda r:r[r["selected"]]["rate"])
    return dict(part=part,n=n,probes=trials,selected=best["selected"],batch=best["eager"]["batch"],
                work_units=sum(2*q["eager"]["examples"] for q in trials),elapsed_s=C.now()-t)


def fit(part,seed):
    assert not (R/"lock.json").exists() and seed in SEEDS
    phase="pilot"
    info=read(R/phase/f"pilot{part}_101.json")["result"]
    precision()
    start=C.now()
    train,val=dataset(part),dataset(part,True)
    n,dev=size(train),size(val)
    batch=info["batch"]
    assert n==info["n"] and n%batch==dev%batch==0
    read_s=C.now()-start
    graph=info["selected"]=="graph"
    epochs=EPOCHS[part]
    net=make(part,seed)
    rng=torch.Generator(device="cuda").manual_seed(398700+seed)
    step=Step(net,objective(part,train),(torch.arange(batch,device="cuda"),),LR[part],graph=graph)
    validate=objective(part,val)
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
        assert np.isfinite(avg+metric)
        curve.append([avg,metric])
        if metric<best:
            selected=e+1
            best=metric
            snapshot=C.cpu_state(net)
        if e==0 or (e+1)%10==0:
            print("EPOCH",part,seed,e+1,round(metric,6),flush=True)
    f=S/"models"/filename(part,seed)
    C.store(f,snapshot)
    print("TRAINED",part,seed,selected,round(best,6),round(compute,3),flush=True)
    return dict(part=part,seed=seed,n=n,dev=dev,epochs=epochs,batch=batch,lr=LR[part],graph=graph,
                choice=selected,best=best,curve=curve,params=sum(p.numel() for p in net.parameters()),name=f.name,
                sha=digest(f),rate=n*epochs/compute,compute=compute,work_units=n*epochs,read_s=read_s,wall_s=C.now()-start)
