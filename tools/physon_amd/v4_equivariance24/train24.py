"""Training data, matched ablation and fixed-size CUDA graph measurements."""
import os,time,sys,gc,shutil
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
from env24 import ROOT,read,write,sha,clock,runtime,SEEDS
from network24 import Field24,loss
from collect24 import COUNT,plan
from interior19 import profile,LIMIT
from common import SHAPES
from trainer_step import Step

LR=.0016
EPOCHS=32
DATA={}


def index_data(job="learn_data"):
    base=ROOT/"records"/job
    finished=read(base/"done.json")
    assert finished["ok"]
    datasets={s:[] for s in COUNT}
    for j in finished["completed"]:
        meta=read(base/f"ok-{j:04d}.json")
        item,v=meta["item"],meta["result"]
        s,i=item["stage"],item["index"]
        assert (v["mode"],v["code"],v["seed"])==plan(s,i)
        datasets[s].append(v)
    data=ROOT/"data"
    cache=Path(os.environ["TEMP24"])/"features"
    cache.mkdir(exist_ok=True)
    totals={}
    for s,rows in datasets.items():
        rows.sort(key=lambda r:r["start"])
        assert len(rows)==COUNT[s] and [q["start"] for q in rows]==[i*256 for i in range(COUNT[s])]
        for v in rows:
            f=data/s/v["file"]
            assert sha(f)==v["sha"]
            if s!="calibration":
                dest=cache/s/v["file"]
                dest.parent.mkdir(exist_ok=True)
                if not dest.exists():
                    shutil.copyfile(f,dest)
                assert sha(dest)==v["sha"]
        totals[s]=dict(n=sum(r["n"] for r in rows),bytes=sum(r["bytes"] for r in rows),n_files=len(rows))
    write(data/"training.json",dict(job=job,totals=totals,items=datasets))
    return totals


def pad(z,kind):
    f,n,e=LIMIT
    b=z["signal"].size(0)
    nf=f-z["signal"].size(1)
    nn=n-z["node"].size(1)
    ne=e-z["link"].size(1)
    nk=3-z["materials"].size(1)
    assert min(nf,nn,ne,nk)>=0
    q=dict(signal=F.pad(z["signal"],(0,0,0,0,0,0,0,nf)),skin=F.pad(z["skin"],(0,nf)),
           materials=F.pad(z["materials"],(0,0,0,nk)),mask=(torch.arange(3)<3-nk).expand(b,-1),
           node=F.pad(z["node"],(0,0,0,0,0,nn)),typed=F.pad(z["typed"],(0,0,0,0,0,nk,0,nn)),
           link=F.pad(z["link"],(0,0,0,0,0,ne)),prob=F.pad(z["prob"],(0,nk,0,nn)),
           absent=F.pad(z["absent"],(0,ne)),sites=(torch.arange(n)<n-nn).expand(b,-1),
           edges=(torch.arange(e)<e-ne).expand(b,-1),shape=torch.full((b,),kind,dtype=torch.long))
    return q


def dataset(stage,compact=False):
    if stage not in ("fit","validation"):
        raise ValueError("No calibration or assessment labels in optimizer")
    if (stage,compact) in DATA:
        return DATA[stage,compact]
    path=Path(os.environ["TEMP24"])/"features"/stage
    rows=read(ROOT/"data/training.json")["items"][stage]
    if compact: rows=rows[:24]
    parts=[]
    for v in rows:
        f=path/v["file"]
        assert sha(f)==v["sha"]
        parts.append(pad(torch.load(f,map_location="cpu",weights_only=True),v["code"]))
    z={k:torch.cat([q[k] for q in parts]).cuda() for k in parts[0]}
    DATA[stage,compact]=z
    return z


def make(seed,slot):
    torch.manual_seed(672400+seed)
    return Field24(slot).cuda()


def load_model(seed,version,device="cuda",lock=None):
    if version not in ("set","slot") or seed not in SEEDS:
        raise ValueError(version)
    f=ROOT/"private"/f"{version}_{seed}.pt"
    if lock is not None:
        assert sha(f)==lock["weights"][f.name]
    model=Field24(version=="slot")
    model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True),strict=True)
    return model.to(device).requires_grad_(False).eval()


def bench(geo):
    t=clock()
    tr=dataset("fit",True)
    n=len(tr["shape"])
    records=[]
    f=lambda net,ix:loss(net,tr,geo,ix)
    for bs in (32,64,128,256):
        batches=torch.randperm(n,device="cuda",generator=torch.Generator(device="cuda").manual_seed(224769))[:bs*20].split(bs)
        assert len(batches)==20 and batches[-1].numel()==bs
        reference=None
        for graph in (False,True):
            model=make(101,False)
            torch.cuda.reset_peak_memory_stats()
            before=clock()
            step=Step(model,f,(batches[0],),LR,graph=graph)
            values=torch.empty(20,device="cuda")
            for j,idx in enumerate(batches):
                if j==4: start=clock()
                values[j]=step((idx,),j/20.)
            end=clock()
            trace=values.cpu().numpy().astype(float)
            if reference is None: reference=trace
            rel=float(abs(trace-reference).sum()/abs(reference).sum())
            assert np.isfinite(trace).all()
            row=dict(bs=bs,graph=graph,trace=trace.tolist(),warmup=4,effective=16*bs,steady=end-start,
                     all=end-before,relative=rel,rate=16*bs/(end-start),peak=torch.cuda.max_memory_allocated()/1048576)
            records.append(row)
            print("THROUGHPUT",bs,graph,int(row["rate"]),rel,round(row["peak"]),flush=True)
            del step,model
            gc.collect()
            torch.cuda.empty_cache()
    choice=max((v for v in records if v["relative"]<.003),key=lambda v:v["rate"])
    return dict(variants=records,choice=choice,total=clock()-t,summary=[choice["bs"],choice["graph"],choice["rate"]])


def train(item):
    app=runtime()
    geometry=profile([app.app.primary.domain(s)[0] for s in SHAPES[:4]])
    if item["op"]=="timing":
        return bench(geometry)
    version,seed=item["version"],item["seed"]
    assert version in ("set","slot") and seed in SEEDS
    t=clock()
    tr=dataset("fit")
    dev=dataset("validation")
    n,nv=len(tr["shape"]),len(dev["shape"])
    assert read(ROOT/"data/training.json")["totals"]["fit"]["n"]==n
    choice=read(ROOT/"records"/item["timing"]/"ok-0000.json")["result"]["choice"]
    bs=choice["bs"]
    assert n%bs==nv%bs==0
    model=make(seed,version=="slot")
    step=Step(model,lambda net,i:loss(net,tr,geometry,i),(torch.arange(bs,device="cuda"),),LR,graph=choice["graph"])
    vid=torch.arange(nv,device="cuda").split(bs)
    rng=torch.Generator(device="cuda").manual_seed(699901+seed)
    curve=[]
    best=float("inf")
    prep=clock()-t
    for epoch in range(EPOCHS):
        model.train()
        values=torch.empty(n//bs,device="cuda")
        start=clock()
        for j,idx in enumerate(torch.randperm(n,generator=rng,device="cuda").split(bs)):
            values[j]=step((idx,),(epoch+j*bs/n)/EPOCHS)
        elapsed=clock()-start
        model.eval()
        with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
            scores=torch.stack([loss(model,dev,geometry,i) for i in vid])
        fit=float(values.mean())
        error=float(scores.mean())
        assert np.isfinite(fit+error)
        curve.append(dict(epoch=epoch+1,loss=fit,validation=error,seconds=elapsed,rate=n/elapsed))
        if error<best:
            best=error
            chosen=epoch+1
            weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch%3==0 or epoch==EPOCHS-1:
            print("FIT",version,seed,epoch+1,round(fit,6),round(error,6),int(n/elapsed),flush=True)
    file=ROOT/"private"/f"{version}_{seed}.pt"
    with file.open("xb") as f:
        torch.save(weights,f)
    return dict(seed=seed,variant=version,bs=bs,graph=choice["graph"],lr=LR,n=n,nv=nv,preparation=prep,
          epochs=EPOCHS,curve=curve,best=best,selected=chosen,sha=sha(file),file=file.name,
          total=clock()-t,parameters=sum(q.numel() for q in model.parameters()),summary=[version,seed,chosen,best])
