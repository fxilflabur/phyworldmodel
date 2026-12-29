"""A controlled second-stage ablation. Both options see identical families, initial posteriors and optimizer steps."""
import os,gc,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from env24 import ROOT,SEEDS,clock,sha,read,write,runtime
from trainer_step import Step
from common import SHAPES
from interior19 import LIMIT,profile
from update24 import Revision,objective

LR=.00145
EPOCHS=24
CACHE={}


def batch_data(stage,small=False):
    if stage not in ("expansion","expval","expcal"):
        raise ValueError("Improper training data")
    if (stage,small) in CACHE:
        return CACHE[stage,small]
    rows=read(ROOT/"data/revision.json")["items"][stage]
    if small: rows=rows[:24]
    column=[]
    for r in rows:
        f=Path(os.environ["TEMP24"])/"stage2"/stage/r["file"]
        assert sha(f)==r["sha"]
        d=torch.load(f,map_location="cpu",weights_only=True)
        n=LIMIT[1]-d["q"].size(1)
        e=LIMIT[2]-d["g"].size(1)
        b,m,k=d["q"].shape
        missing=3-k
        assert min(n,e,missing)>=0
        vals=dict(q=F.pad(d["q"],(0,missing,0,n)),g=F.pad(d["g"],(0,e)),
                  materials=F.pad(d["materials"],(0,0,0,missing)),prob=F.pad(d["prob"],(0,missing,0,n)),
                  absent=F.pad(d["absent"],(0,e)),mask=(torch.arange(3)<k).expand(b,-1),
                  sites=(torch.arange(LIMIT[1])<m).expand(b,-1),edges=(torch.arange(LIMIT[2])<d["g"].size(1)).expand(b,-1),
                  shape=torch.full((b,),r["code"],dtype=torch.long))
        for v in ("original_","residual_"):
            vals[v+"typed"]=F.pad(d[v+"typed"],(0,0,0,0,0,missing,0,n))
            vals[v+"link"]=F.pad(d[v+"link"],(0,0,0,0,0,e))
            vals[v+"node"]=F.pad(d[v+"node"],(0,0,0,0,0,n))
        column.append(vals)
    result={k:torch.cat([x[k] for x in column]).cuda() for k in column[0]}
    CACHE[stage,small]=result
    return result


def make(seed):
    torch.manual_seed(2401800+seed)
    return Revision().cuda()


def train(item):
    app=runtime()
    geo=profile([app.app.primary.domain(s)[0] for s in SHAPES[:4]])
    t0=clock()
    benchmark=item["op"]=="timing2"
    d=batch_data("expansion",benchmark)
    kind="residual" if benchmark else item["version"]
    n=len(d["q"])
    assert kind in ("original","residual")
    f=lambda net,ix:objective(net,d,geo,ix,kind)
    if benchmark:
        trials=[]
        for bs in (32,64,128,256):
            batches=torch.randperm(n,device="cuda",generator=torch.Generator(device="cuda").manual_seed(81260))[:20*bs].split(bs)
            assert len(batches)==20
            first=None
            for graph in (False,True):
                model=make(101)
                torch.cuda.reset_peak_memory_stats()
                before=clock()
                step=Step(model,f,(batches[0],),LR,graph=graph)
                values=torch.zeros(20,device="cuda")
                for j,idx in enumerate(batches):
                    if j==4:
                        start=clock()
                    values[j]=step((idx,),j/20.)
                end=clock()
                trace=values.cpu().numpy().astype(float)
                if first is None: first=trace
                rel=float(abs(trace-first).sum()/abs(first).sum())
                assert np.isfinite(trace).all()
                row=dict(bs=bs,graph=graph,trace=trace.tolist(),warmup=4,effective=16*bs,steady=end-start,
                         all=end-before,relative=rel,rate=16*bs/(end-start),peak=torch.cuda.max_memory_allocated()/1048576)
                trials.append(row)
                print("THROUGHPUT",bs,graph,int(row["rate"]),rel,round(row["peak"]),flush=True)
                del step,model
                gc.collect()
                torch.cuda.empty_cache()
        q=max([r for r in trials if r["relative"]<.003],key=lambda r:r["rate"])
        return dict(variants=trials,choice=q,total=clock()-t0,summary=[q["bs"],q["graph"],q["rate"]])
    assert n==84*256
    val=batch_data("expval")
    nv=len(val["q"])
    method=read(ROOT/"records"/item["timing"]/"ok-0000.json")["result"]["choice"]
    bs=method["bs"]
    assert n%bs==nv%bs==0
    seed=item["seed"]
    net=make(seed)
    rng=torch.Generator(device="cuda").manual_seed(2624000+seed)
    step=Step(net,f,(torch.arange(bs,device="cuda"),),LR,graph=method["graph"])
    val_ix=torch.arange(nv,device="cuda").split(bs)
    curve=[]
    best=float("inf")
    prep=clock()-t0
    for e in range(EPOCHS):
        net.train()
        trace=torch.empty(n//bs,device="cuda")
        start=clock()
        for j,ix in enumerate(torch.randperm(n,device="cuda",generator=rng).split(bs)):
            trace[j]=step((ix,),(e+j*bs/n)/EPOCHS)
        dt=clock()-start
        net.eval()
        with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
            scores=torch.stack([objective(net,val,geo,idx,kind) for idx in val_ix])
        fit=float(trace.mean())
        development=float(scores.mean())
        assert np.isfinite(fit+development)
        curve.append(dict(epoch=e+1,loss=fit,validation=development,seconds=dt,rate=n/dt))
        if development<best:
            best=development
            epoch=e+1
            state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        if e%3==0 or e+1==EPOCHS:
            print("UPDATE",kind,seed,e+1,fit,development,int(n/dt),flush=True)
    target=ROOT/"private"/f"{kind}_{seed}.pt"
    with target.open("xb") as fp:
        torch.save(state,fp)
    return dict(seed=seed,variant=kind,bs=bs,graph=method["graph"],lr=LR,n=n,nv=nv,preparation=prep,
                epochs=EPOCHS,curve=curve,best=best,selected=epoch,sha=sha(target),file=target.name,
                total=clock()-t0,parameters=sum(v.numel() for v in net.parameters()),summary=[kind,seed,epoch,best])
