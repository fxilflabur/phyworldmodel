"""Shared training harness. Losses see labels, features in the models do not."""
import gc
import torch
from torch.nn import functional as F
import numpy as np
from gate32 import W,S,R,digest,read
from origin17 import C,SEEDS,Mesh3
from prepare17 import dataset,DEV,BLOCKS
from train4 import precision
from training import Step,benchmark
from local15 import LocalTransformer
from inverse16 import InternalTransformer
from support17 import EdgeEvidence,MODES

LR={15:.0016,16:.0018,17:.002}
EPOCHS={15:16,16:44,17:14}
BATCHES={15:(32,64,128),16:(32,64,128),17:(32,64,128)}
PATHS={15:("node",),16:("field",),17:MODES}


def make(stage,seed,mode):
    assert mode in PATHS[stage]
    torch.manual_seed(271000+1000*stage+seed)
    if stage==17:
        return EdgeEvidence(mode).cuda()
    mesh=Mesh3("cuda")
    return (LocalTransformer if stage==15 else InternalTransformer)(mesh).cuda()


def size(stage,d):
    return len(next(iter(d.values())))*(5 if stage==15 else 1)


def objective(stage,d):
    def local(net,idx):
        i=idx//5
        t=(idx%5)+3
        ix=t[:,None]-torch.arange(3,-1,-1,device=idx.device)
        live=d["live"][i,t]
        state=d["node"][i[:,None],ix].transpose(1,2)
        camera=d["camera"][i[:,None],ix].transpose(1,2)
        change=net(state,camera,live)
        # Compare only within-body motion. The rigid translation pathway is identical across methods.
        physical=change[:,:150]
        striker=change[:,150:]
        y=torch.cat((physical-physical.mean(1,keepdim=True),striker-striker.mean(1,keepdim=True)),1)
        error=y-d["target"][i,t]
        dx,dv=error.split(3,-1)
        rho=lambda e:((1.+e.square()).sqrt()-1.)
        return rho(dx*120.).mean()+rho(dv*14.).mean()+.25*rho((dx+.08*dv)*90.).mean()

    def inverse(net,idx):
        field,sd,logit=net(d["x"][idx])
        target=d["field"][idx]
        diff=field-target
        centered=diff-diff.mean(-1,keepdim=True)
        # Supervise uncertainty separately without an incentive to distort the point prediction.
        nll=sd.log()+.5*(diff.detach()/sd).square()
        loss=F.binary_cross_entropy_with_logits(logit,d["gap"][idx].float())
        return 5.*diff.square().mean()+2.*centered.square().mean()+loss+.035*nll.mean()

    def evidence(net,idx):
        y=net(d["local"][idx].float(),d["readings"][idx].float(),
              d["neighbors"][idx].float(),d["mask"][idx])
        z=F.binary_cross_entropy_with_logits(y,d["target"][idx],reduction="none")
        alive=d["live"][idx].float()
        return ((z[...,0]+.25*z[...,1])*alive).sum()/alive.sum().clamp_min(1)

    return {15:local,16:inverse,17:evidence}[stage]


def filename(stage,seed,mode):
    return f"s{stage}_{mode}_{seed}.pt"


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
    mode={15:"node",16:"field",17:"kv"}[stage]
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
