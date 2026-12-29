"""Deterministic development-only model selection with paired graph/eager benchmarks."""
import sys,gc,time
from pathlib import Path
import torch
import numpy as np
from common import runtime,ROOT,RECEIPT,SEEDS,cat,read,write,sha,timed,sync,LOG
from trainer_step import Step

CONFIG={"events":("motion",24,.0014,(32,64,128)),
        "breaks":("hazard",14,.0014,(256,512,1024)),
        "repeat":("repeat",16,.0011,(32,64,128))}


def dataset(folder,split,partition="all"):
    manifest=read(folder/"manifest.json")
    assert split==manifest["split"]
    items=manifest["items"]
    if partition!="all":
        assert split=="cal" and len(items)%2==0 and partition in ("dev","tune")
        items=items[:len(items)//2] if partition=="dev" else items[len(items)//2:]
    records=[]
    for j,row in enumerate(items):
        path=folder/row["name"]
        if path.parent!=folder or row["sha"]!=sha(path):
            raise RuntimeError("Source digest failed")
        data=torch.load(path,map_location="cpu",weights_only=True)
        records.append(data)
    result=cat(records)
    n=len(next(iter(result.values())))
    assert all(len(v)==n for v in result.values())
    return {k:v.to("cuda") for k,v in result.items()},n


def load_data(track):
    folder=CONFIG[track][0]
    tr,n=dataset(ROOT/"private"/(folder+"-fit"),"fit")
    val,nv=dataset(ROOT/"private"/(folder+"-cal"),"cal","dev")
    assert n>nv
    return tr,n,val,nv


def spec(track):
    if track=="repeat":
        from stream21 import Repeat,objective
        return Repeat,objective
    if track=="events":
        from events21 import EventStream,objective
        return EventStream,objective
    if track=="breaks":
        from timing23 import TimeHead,objective
        return TimeHead,objective
    raise ValueError(track)


def construct(track,seed):
    torch.manual_seed(230000+seed+(1000 if track=="events" else 2000))
    return spec(track)[0]().cuda()


def snapshot(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}


def check_training(track,data,n,lr,bs):
    obj=spec(track)[1]
    full=lambda net,ids:obj(net,data,ids)
    indices=torch.randperm(n,device="cuda",generator=torch.Generator(device="cuda").manual_seed(623491))[:bs*22]
    assert len(indices)==bs*22
    batches=indices.split(bs)
    trial=dict(batch=bs)
    for capture in (False,True):
        name="graph" if capture else "eager"
        net=construct(track,101)
        losses=torch.empty(len(batches),device="cuda")
        with timed(track+"_bench_"+name,bs*len(batches),batch=bs):
            step=Step(net,full,(batches[0],),lr,graph=capture)
            for i,ix in enumerate(batches):
                if i==6:
                    sync()
                    torch.cuda.reset_peak_memory_stats()
                    t=time.monotonic()
                losses[i]=step((ix,),i/len(batches))
            sync()
            seconds=time.monotonic()-t
        values=losses.cpu().double().numpy()
        assert np.isfinite(values).all()
        trial[name]=dict(steady=seconds,steps=16,examples=16*bs,warm=6,rate=16*bs/seconds,
                         peak_mib=LOG[-1]["peak_mib"],loss=values.tolist(),total_s=LOG[-1]["seconds"])
        del step,net
        gc.collect()
    a,b=[np.asarray(trial[k]["loss"]) for k in ("eager","graph")]
    trial["relative"]=float(np.abs(a-b).mean()/np.abs(a).mean())
    trial["pick"]="graph" if trial["relative"]<.005 and trial["graph"]["rate"]>1.02*trial["eager"]["rate"] else "eager"
    trial["rate"]=trial[trial["pick"]]["rate"]
    return trial


def fit_one(track,seed,tr,n,val,nv,choice):
    _,epochs,lr,_=CONFIG[track]
    net=construct(track,seed)
    loss=spec(track)[1]
    bs=choice["batch"]
    assert n%bs==0 and nv%bs==0
    step=Step(net,lambda h,i:loss(h,tr,i),(torch.arange(bs,device="cuda"),),lr,graph=choice["pick"]=="graph")
    generator=torch.Generator(device="cuda").manual_seed(84001+seed)
    vid=torch.arange(nv,device="cuda").split(bs)
    best=float("inf")
    curve=[]
    for epoch in range(epochs):
        net.train()
        train=torch.empty(n//bs,device="cuda")
        sync()
        t=time.monotonic()
        for i,ix in enumerate(torch.randperm(n,generator=generator,device="cuda").split(bs)):
            train[i]=step((ix,),(epoch+i*bs/n)/epochs)
        sync()
        fit_seconds=time.monotonic()-t
        net.eval()
        with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
            score=float(torch.stack([loss(net,val,ix) for ix in vid]).mean())
        v=float(train.mean())
        assert np.isfinite(score+v)
        curve.append(dict(epoch=epoch+1,train=v,dev=score,fit_s=fit_seconds,rate=n/fit_seconds))
        if score<best:
            best=score
            state=snapshot(net)
            chosen=epoch+1
        if epoch%4==0 or epoch==epochs-1:
            print("TRAIN",track,seed,epoch+1,round(v,6),round(score,6),round(n/fit_seconds),flush=True)
    dest=ROOT/"private"/"weights"/f"{track}_{seed}.pt"
    dest.parent.mkdir(exist_ok=True)
    with dest.open("xb") as f:
        torch.save(state,f)
    meta=dict(track=track,seed=seed,batch=bs,mode=choice["pick"],sha=sha(dest),best=best,
              selected=chosen,curve=curve,parameters=sum(p.numel() for p in net.parameters()),n=n,nv=nv)
    write(RECEIPT/f"fit_{seed}.json",meta)
    print("BEST",track,seed,chosen,best,meta["sha"],flush=True)
    del net,step
    gc.collect()


def train(track,mode):
    t0=time.monotonic()
    with timed("inputs"):
        app=runtime()
        tr,n,val,nv=load_data(track)
        assert mode in ("pilot","train")
    print("DATA",track,n,nv,flush=True)
    if mode=="pilot":
        trials=[]
        for bs in CONFIG[track][-1]:
            row=check_training(track,tr,n,CONFIG[track][2],bs)
            trials.append(row)
            print("BENCHMARK",track,bs,row["pick"],row["relative"],row["rate"],flush=True)
        choice=max(trials,key=lambda x:x["rate"])
        write(RECEIPT/"benchmark.json",dict(track=track,trials=trials,choice=choice,seconds=time.monotonic()-t0))
        return
    basis=sys.argv[3] if len(sys.argv)>3 else "bench_"+track
    bench=read(ROOT/"records"/basis/"benchmark.json")
    choice=bench["choice"]
    assert bench["track"]==track and choice["batch"] in CONFIG[track][-1]
    for seed in SEEDS:
        with timed("fit_"+track,n*CONFIG[track][1],seed=seed,batch=choice["batch"]):
            fit_one(track,seed,tr,n,val,nv,choice)


if __name__=="__main__":
    train(sys.argv[1],sys.argv[2])
