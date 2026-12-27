"""Jointly train the state Transformer and two parameter-matched material observers.

Both material branches see the same detached state embeddings, initial weights,
same measurement sequence and examples. Their only structural difference is the
admissibility of a past material token. Only the loss function reads targets.
"""
import gc
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import core32 as C
from gate32 import W,R,S,success,digest,read
from training import Step,benchmark
from train4 import precision
from inputs7 import PRIORS,SEEDS,FRAMES,load_core,data,weight
from pilot7 import packets,accelerated
from calibrate7 import basic
from observer7 import Observer,prior_view
from engine7 import predict
from world4 import strict
from physics4 import prepare_mesh

EPOCHS=12
LR=.0015
INPUT=("node","edge","seen","active","touch","known","broken","root","error")
LABEL=("gx","gv","first","target")


def seednet(seed):
    torch.manual_seed(732000+seed)
    return Observer().cuda()


def dataset_piece(m,d,output):
    rows=output["trace"]
    assert len(rows)==4
    seq={k:torch.stack([a[0][k] for a in rows],1) for k in INPUT}
    seq["node"]=seq["node"].half()
    seq["edge"]=seq["edge"].half()
    seq["root"]=seq["root"].short()
    # Only targets use truth beyond the packet boundary.
    seq.update(gx=torch.stack([d["x"][:,f]-r[1] for f,r in zip(FRAMES,rows)],1),
               gv=torch.stack([d["v"][:,f]-r[2] for f,r in zip(FRAMES,rows)],1),
               first=d["first"],target=d["target"])
    return seq


@torch.no_grad()
def build(m,base,prior,split,n,fast,collector=None):
    assert split in ("fit","dev") and n%64==0
    strict()
    dataset={}
    logs=[]
    rule=basic(prior)
    for i in range(n//64):
        start=C.now()
        d=data(split,i*64)
        view=prior_view(d)
        ready=C.now()
        timings=[]
        for j in range(2):
            stamp=C.now()
            packs=packets(m,d,j==1)
            out=predict(m,base,collector,view,packs,"K" if collector is None else "M",rule,stop=48,capture=True)
            end=C.now()
            piece=dataset_piece(m,d,out)
            z=(2*i+j)*64
            for k,v in piece.items():
                if not i and not j:
                    dataset[k]=v.new_empty(2*n,*v.shape[1:])
                dataset[k][z:z+64].copy_(v)
            timings.append(dict(packet_s=end-stamp,cache_s=C.now()-end))
            del piece,out,packs,v
        logs.append(dict(index=i,read_s=ready-start,both=timings,seconds=C.now()-start))
        del view,d
    return dataset,dict(scenes=n,sequences=2*n,records=8*n,logs=logs,
                     bytes=sum(x.numel()*x.element_size() for x in dataset.values()))


def reduction(val,valid):
    return (val*valid).sum()/valid.sum().clamp_min(1)


def sequence_loss(m,net,x,y):
    states=[None,None]
    pieces=[]
    for j,frame in enumerate(FRAMES):
        a={k:x[k][:,j] for k in INPUT}
        dx,dv,h=net.motion(m,a)
        ex=(dx-y["gx"][:,j])*1000.
        ev=(dv-y["gv"][:,j])*85.
        ax=reduction(((1+ex.square()).sqrt()-1.).mean(-1),a["seen"])
        av=reduction(((1+ev.square()).sqrt()-1.).mean(-1),a["seen"])
        failed=y["first"]<=4*frame
        available=a["touch"]&~failed
        unknown=a["touch"]&~a["known"]
        row=[.30*ax,.70*av]
        for b in (0,1):
            states[b],post,logit=net.material(m,a,h,states[b],bool(b))
            k,c,sk,sc,_=post.unbind(-1)
            # Proper Gaussian NLL, in fixed dimensionless units, and a Bernoulli score.
            nk=.5*((y["target"][...,0]-k)/sk).square()+torch.log(sk/.32)
            nc=.5*((y["target"][...,1]-c)/sc).square()+torch.log(sc/.012)
            event=F.binary_cross_entropy_with_logits(logit,failed.float(),reduction="none")
            row.extend((.20*reduction(nk,available),.35*reduction(nc,available),2.*reduction(event,unknown)))
        pieces.append(torch.stack(row))
    return torch.stack(pieces).mean(0)


def objective(m,dataset):
    def fn(net,idx):
        x={k:dataset[k][idx] for k in INPUT}
        y={k:dataset[k][idx] for k in LABEL}
        return sequence_loss(m,net,x,y).sum()
    return fn


def profile(seed):
    m=prepare_mesh(C.Mesh())
    fast=accelerated()
    net=load_core("FT2",seed,fast)
    tr,stats=build(m,net,"FT2","fit",128,fast)
    model=seednet(seed)
    fn=objective(m,tr)
    batch=torch.arange(4,device=m.device)
    init=fn(model,batch)
    init.backward()
    grads={k:sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)
           for k,mod in model.named_children()}
    assert all(v>0 and np.isfinite(v) for v in grads.values())
    assert all(torch.equal(v,model.instant.state_dict()[k]) for k,v in model.memory.state_dict().items())
    sizes={k:sum(p.numel() for p in mod.parameters()) for k,mod in model.named_children()}
    assert sizes==dict(motion=18132,memory=4485,instant=4485)
    del model,init
    precision()
    order=torch.randperm(256,device=m.device,generator=torch.Generator(device=m.device).manual_seed(12307))
    results=[]
    skipped=[]
    for bs in (4,8,16):
        torch.cuda.empty_cache()
        free,total=torch.cuda.mem_get_info()
        cap=min(.78*total,.87*(free+torch.cuda.memory_reserved()))/2**20
        if results and 2*max(results[-1][k]["peak_MiB"] for k in ("graph","eager"))+stats["bytes"]*3.5/2**20>cap:
            skipped.append(bs)
            continue
        batches=[(x,) for x in order.split(bs)]
        r=benchmark(lambda:seednet(seed),fn,batches,LR,warm=64//bs,reps=192//bs)
        print("BS",bs,r["selected"],r["speedup"],r[r["selected"]]["rate"],r["graph"]["peak_MiB"],flush=True)
        results.append(r)
    best=max(results,key=lambda a:a[a["selected"]]["rate"])
    return dict(status="PASS",fit=stats,trials=results,skipped=skipped,grads=grads,sizes=sizes,
                setting=dict(batch=best["eager"]["batch"],graph=best["selected"]=="graph"),
                work_units=len(results)*384)


def fit(prior,seed):
    assert not (R/"lock.json").exists() and seed in SEEDS and prior in PRIORS
    success("profile",1)
    p=read(R/"profile/profile7_101.json")["result"]
    assert p["status"]=="PASS"
    cfg=p["setting"]
    bs=cfg["batch"]
    start=C.now()
    m=prepare_mesh(C.Mesh())
    fast=accelerated()
    base=load_core(prior,seed,fast)
    tr,logs=build(m,base,prior,"fit",512,fast)
    dev,valid=build(m,base,prior,"dev",64,fast)
    precision()
    net=seednet(seed)
    origin=C.cpu_state(net)
    objective_tr=objective(m,tr)
    objective_dev=objective(m,dev)
    ready=C.now()
    step=Step(net,objective_tr,(torch.arange(bs,device=m.device),),LR,graph=cfg["graph"])
    best=float("inf")
    elapsed=0.
    trace=[]
    rng=torch.Generator(device=m.device).manual_seed(seed+736000)
    for ep in range(EPOCHS):
        net.train()
        t=C.now()
        values=torch.empty(1024//bs,device=m.device)
        for j,idx in enumerate(torch.randperm(1024,generator=rng,device=m.device).split(bs)):
            values[j]=step((idx,),(ep+j*bs/1024)/EPOCHS)
        elapsed+=C.now()-t
        net.eval()
        with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
            loss=float(torch.stack([objective_dev(net,ix) for ix in torch.arange(128,device=m.device).split(bs)]).mean())
        avg=float(values.mean())
        assert np.isfinite(avg+loss)
        if loss<best:
            choice=ep+1
            snapshot=C.cpu_state(net)
            best=loss
        trace.append(dict(epoch=ep+1,loss=avg,dev=loss,compute=elapsed,wall=C.now()-ready))
        if ep in (0,3,7,11):
            print("OBS",prior,seed,ep+1,avg,loss,flush=True)
    diff={k:float(sum((snapshot[name]-v).double().square().sum() for name,v in origin.items()
                        if name.startswith(k+"."))**.5) for k in ("motion","memory","instant")}
    assert all(q>0 for q in diff.values())
    assert any(not torch.equal(snapshot[k],snapshot[k.replace("instant.","memory.")]) for k in snapshot if k.startswith("instant."))
    file=S/f"models/{prior}_{seed}.pt"
    C.store(file,snapshot)
    del step,net
    gc.collect()
    return dict(seed=seed,prior=prior,parent=digest(weight(prior,seed)),hash=digest(file),choice=choice,best=best,
                config=cfg,trace=trace,fit=logs,dev=valid,lr=LR,epochs=EPOCHS,change=diff,
                load_s=ready-start,compute=elapsed,rate=1024*EPOCHS/elapsed,work_units=1024*EPOCHS,seconds=C.now()-start)


def reload_observer(prior,seed):
    q=read(R/f"train/train{prior}_{seed}.json")["result"]
    f=S/f"models/{prior}_{seed}.pt"
    assert digest(f)==q["hash"] and digest(weight(prior,seed))==q["parent"]
    obs=Observer()
    obs.load_state_dict(C.pack(f),strict=True)
    return obs.requires_grad_(False).eval().cuda()
