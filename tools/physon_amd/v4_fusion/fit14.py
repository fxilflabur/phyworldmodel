"""Training objective modules and matched pilot benchmark, never imported by the deployed model."""
from pathlib import Path
import gc
import torch
import numpy as np
from torch.nn import functional as F
from gate32 import R,S,W,digest,read,persist,success
import core32 as C
from train4 import precision
from training import Step,benchmark
from observer13 import MultiView
from belief14 import Evidence
from memory11 import MaterialTime
from restore12 import RobustVision
from camera9 import MODES
from cache14 import dataset,receipt,BLOCKS
from base14 import SEEDS,parents

# Multiple profiles, same cases, precision, seed, LR and loss within each graph comparison.
RATES={11:.002,12:.0015,13:.0018,14:.0018}
EPOCHS={11:12,12:16,13:36,14:30}
CAND={11:(32,64,128),12:(4,8,16),13:(16,32,64),14:(16,32,64)}
HEAD={11:MaterialTime,12:RobustVision,13:MultiView,14:Evidence}


def objective(stage,data,mode):
    def bond(net,idx):
        x=data["x"][idx].float()
        p=net(x)
        y=data["label"][idx]
        mask=data["live"][idx].float()
        state,k,c=y.unbind(-1)
        guess=F.binary_cross_entropy_with_logits(p[...,0],state,reduction="none")
        regression=(p[...,1]-(k-2.)/.45).square()+(p[...,2]-(c-.072)/.02).square()
        return ((guess+.045*regression)*mask).sum()/mask.sum().clamp_min(1.)

    def image(net,idx):
        x={key:data[key][idx] for key in ("pixels","phase","offset","flux")}
        out=net([{k:v[:,j] for k,v in x.items()} for j in range(5)],mode)
        proposal,logit,_,sigma=[torch.stack(z,1) for z in zip(*out)]
        target=data["target"][idx,1:]
        visible=(data["visible"][idx,1:]&net.access[MODES.index(mode)].bool()).any(-1)
        err=proposal-target
        risk=(1.+(err*400.).square()).sqrt().mean(-1)-1.
        # Confidence learns the observed tracking error with no gradient shortcut into position.
        goal=(err.detach().square().sum(-1)+2.5e-7).sqrt()
        calibration=F.smooth_l1_loss(sigma.log(),goal.log(),reduction="none")
        miss=F.binary_cross_entropy_with_logits(logit,visible.float())
        return ((risk+.18*calibration)*visible).sum()/visible.sum().clamp_min(1.)+.14*miss

    def motion(net,idx):
        a=data["x"][idx]
        y=data["label"][idx]
        d,_=net(a)
        dx=(d[...,:3]-y[...,:3])*100.
        dv=(d[...,3:]-y[...,3:])*14.
        w=(a[...,3].sum(-1)>0.).float()
        value=(1.+dx.square()).sqrt().mean(-1)+(1.+dv.square()).sqrt().mean(-1)-2.
        return (w*value).sum()/w.sum().clamp_min(1.)

    def hidden(net,idx):
        logits=net(data["x"][idx])
        target=data["label"][idx,None].expand(-1,8)
        ce=F.cross_entropy(logits.flatten(0,1),target.reshape(-1),reduction="none").view(-1,8)
        return .45*ce[:,3:].mean()+.55*ce[:,-1].mean()

    return {11:bond,12:image,13:motion,14:hidden}[stage]

def make(stage,seed):
    torch.manual_seed(614000+stage*1000+seed)
    return HEAD[stage]().cuda()


def paths(stage):
    return ("V","VD") if stage==12 else ("main",)


def filename(stage,seed,mode):
    return f"f{stage}_{mode}_{seed}.pt"


def learned(stage,seed,mode="main",locked=False):
    path=S/"models"/filename(stage,seed,mode)
    if locked:
        key=read(R/"lock.json")["weights"][path.name]
    else:
        key=read(R/f"fit/fit{stage}_{seed}.json")["result"]["models"][mode]["sha"]
    assert digest(path)==key
    model=HEAD[stage]()
    model.load_state_dict(C.pack(path),strict=True)
    return model.cuda().eval().requires_grad_(False)


def count(data):
    n=len(next(iter(data.values())))
    assert all(len(v)==n for v in data.values())
    return n


def pilot(stage):
    assert not (R/"lock.json").exists()
    precision()
    data=dataset(stage,False)
    before=C.now()
    n=count(data)
    order=torch.randperm(n,device="cuda",generator=torch.Generator(device="cuda").manual_seed(61011))
    choose=[]
    for bs in CAND[stage]:
        assert n%bs==0
        warm=1 if stage==12 else 2
        reps=min(16,n//bs-warm)
        assert reps>=2
        trial=benchmark(lambda:make(stage,101),objective(stage,data,paths(stage)[-1]),
                        [(i,) for i in order.split(bs)],RATES[stage],warm=warm,reps=reps)
        choose.append(trial)
        best=trial[trial["selected"]]
        print("PROFILE",stage,bs,trial["selected"],round(best["rate"],1),round(best["peak_MiB"]),flush=True)
    win=max(choose,key=lambda x:x[x["selected"]]["rate"])
    return dict(stage=stage,fit=n,probes=choose,selected=win["selected"],batch=win["eager"]["batch"],
                work_units=sum(2*a["eager"]["examples"] for a in choose),seconds=C.now()-before)


def train(stage,seed):
    assert seed in SEEDS and not (R/"lock.json").exists()
    cfg=read(R/f"pilot/pilot{stage}_101.json")["result"]
    batch=cfg["batch"]
    graph=cfg["selected"]=="graph"
    precision()
    start=C.now()
    trainset=dataset(stage,False)
    dev=dataset(stage,True)
    n=count(trainset)
    valid=count(dev)
    assert valid%batch==0 and n%batch==0 and n==cfg["fit"]
    read_s=C.now()-start
    epochs=EPOCHS[stage]
    records={}
    for arm in paths(stage):
        net=make(stage,seed)
        loss=objective(stage,trainset,arm)
        evaluate=objective(stage,dev,arm)
        forward=Step(net,loss,(torch.arange(batch,device="cuda"),),RATES[stage],graph=graph)
        order=torch.Generator(device="cuda").manual_seed(seed+714000)
        best=float("inf")
        curve=[]
        active=0.
        for e in range(epochs):
            net.train()
            cost=torch.empty(n//batch,device="cuda")
            start_e=C.now()
            for j,index in enumerate(torch.randperm(n,device="cuda",generator=order).split(batch)):
                cost[j]=forward((index,),(e+j*batch/n)/epochs)
            active+=C.now()-start_e
            net.eval()
            with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
                score=float(torch.stack([evaluate(net,i) for i in torch.arange(valid,device="cuda").split(batch)]).mean())
            avg=float(cost.mean())
            assert np.isfinite(avg+score)
            curve.append([avg,score])
            if score<best:
                best=score
                checkpoint=C.cpu_state(net)
                chosen=e+1
        target=S/"models"/filename(stage,seed,arm)
        C.store(target,checkpoint)
        records[arm]=dict(sha=digest(target),name=target.name,choice=chosen,loss=curve,best=best,compute_s=active,
                     rate=n*epochs/active,params=sum(p.numel() for p in net.parameters()))
        print("TRAIN",stage,arm,seed,chosen,round(best,6),round(active,3),flush=True)
        del net,forward
        gc.collect()
    return dict(seed=seed,stage=stage,n=n,dev=valid,epochs=epochs,batch=batch,graph=graph,models=records,
                seconds=C.now()-start,work_units=n*epochs*len(records),read_s=read_s,lr=RATES[stage])
