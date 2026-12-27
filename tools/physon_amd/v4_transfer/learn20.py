"""Same CUDA graph/eager pilot and development-only best epoch rule for all parts."""
import gc
import torch
from torch.nn import functional as F
import numpy as np
from gate32 import W,R,S,digest,read
from parents20 import C,SEEDS
from collect20 import dataset
from train4 import precision
from training import Step,benchmark
from monitor18 import Reliability
from grid19 import Brick
from families20 import SHAPES
from interior19 import Field,profile

LR=dict(A=.0014,B=.0018,P=.0016,V=.0015,E=.0013)
EPOCHS=dict(A=22,B=52,P=18,V=18,E=26)
BATCHES=dict(A=(32,64,128),B=(32,64,128),P=(32,64,128),V=(32,64,128),E=(32,64,128))


def make(part,seed):
    torch.manual_seed(3948300+1000*ord(part)+seed)
    if part=="E":
        from consistency20 import Evidence
        return Evidence().cuda()
    if part=="A":
        return Reliability().cuda()
    if part=="B":
        return Field().cuda()
    if part=="P":
        from shield20 import Calibrated
        return Calibrated().cuda()
    if part=="V":
        from fracture20 import Hazard
        return Hazard().cuda()
    raise ValueError(part)


def size(d):
    return len(next(iter(d.values())))


def objective(part,d):
    if part=="E":
        from evidence20 import objective as coherence
        return coherence(d)
    if part=="A":
        def observer(net,ix):
            z=net(d["signal"][ix])
            y=d["target"][ix]
            loss=F.binary_cross_entropy_with_logits(z,y,reduction="none")
            return (loss[...,0]+.35*loss[...,1]+.12*loss[...,2]).mean()
        return observer
    if part=="B":
        geometry=profile([Brick(s,False,"cuda") for s in SHAPES[:4]])
        def field(net,ix):
            geo={k:t[d["kind"][ix]] for k,t in geometry.items()}
            mu,sd,logit=net(d["signal"][ix],d["skin"][ix],d["table"][ix],geo)
            nodes,edges=d["nodes"][ix],d["links"][ix]
            avg=lambda x,mask:(x*mask).sum(-1)/mask.sum(-1).clamp_min(1.)
            diff=mu-d["field"][ix]
            center=diff-avg(diff,nodes)[:,None]
            material=5.*diff.square()+2.*center.square()
            nll=sd.log()+.5*(diff.detach()/sd).square()
            bce=F.binary_cross_entropy_with_logits(logit,d["gap"][ix].float(),reduction="none")
            return (avg(material+.035*nll,nodes)+avg(bce,edges)).mean()
        return field
    if part=="P":
        from shield20 import risk_loss
        return risk_loss(d)
    if part=="V":
        from fracture20 import volume_loss
        return volume_loss(d)
    raise ValueError(part)


def filename(part,seed):
    return f"transfer{part}_{seed}.pt"


def load(part,seed,sealed=False):
    f=S/"models"/filename(part,seed)
    phase="fitab" if part in ("A","B") else "fit"+part.lower()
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
        gc.collect()
    best=max(trials,key=lambda r:r[r["selected"]]["rate"])
    return dict(part=part,n=n,probes=trials,selected=best["selected"],batch=best["eager"]["batch"],
                work_units=sum(2*q["eager"]["examples"] for q in trials),elapsed_s=C.now()-t)


def fit(part,seed):
    assert not (R/"lock.json").exists() and seed in SEEDS
    phase="pilotab" if part in ("A","B") else "pilot"+part.lower()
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
