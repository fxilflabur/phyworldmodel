"""Eight separately initialized risk Transformers. No hidden reference fields reach forward()."""
import sys
import gc
import time
import torch
from baseS import HOME,SEEDS,boot,watch,sha,jobs,jsonread,jsonwrite,claim,checkpoint

LR=.0013
EPOCHS=26


def dataset(stage,device="cuda"):
    values=[]
    records={}
    for key,(split,panel,condition,j,n) in jobs():
        if split!=stage:
            continue
        f=HOME/"input"/(key+".pt")
        info=jsonread(f.with_suffix(".json"))
        assert sha(f)==info["sha"] and info["batch"]==2*n and info["condition"]==condition
        values.append(torch.load(f,weights_only=True,map_location="cpu"))
        records[key]=info
    return {k:torch.cat([v[k] for v in values]).to(device) for k in values[0]},records


def learner(seed,device="cuda"):
    from riskS import Calibrator
    torch.manual_seed(2610110+seed)
    return Calibrator().to(device)


def model(seed,digest=None,device="cuda"):
    f=HOME/"weights"/f"model_{seed}.pt"
    assert sha(f)==(digest or jsonread(f.with_suffix(".json"))["sha"])
    net=learner(seed,device)
    net.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"))
    return net.eval().requires_grad_(False)


def bench(loss,n):
    from trainer_step import Step
    rows=[]
    order=torch.randperm(n,device="cuda",generator=torch.Generator(device="cuda").manual_seed(261901))[:3072]
    for bs in (32,64,128):
        for graph in (False,True):
            net=learner(101)
            steps=len(order)//bs
            curve=torch.empty(steps,device="cuda")
            with watch("benchmark",len(order),batch=bs,graph=graph):
                update=Step(net,loss,(order[:bs],),LR,graph=graph)
                for i,b in enumerate(order.split(bs)):
                    if i==steps//4:
                        torch.cuda.synchronize()
                        t=time.monotonic()
                    curve[i]=update((b,),i/steps)
                torch.cuda.synchronize()
                sec=time.monotonic()-t
            assert curve.isfinite().all()
            if not graph:
                baseline=curve.clone()
            diff=float((curve-baseline).abs().sum()/baseline.abs().sum())
            info=dict(batch=bs,graph=graph,rate=(len(order)*3//4)/sec,seconds=sec,relative=diff,
                      peak_mib=torch.cuda.max_memory_allocated()/1048576)
            rows.append(dict(info,losses=curve.cpu().tolist()))
            print("BENCH",info,flush=True)
            del update,net
            gc.collect()
    chosen=max((q for q in rows if q["relative"]<.005),key=lambda x:x["rate"])
    jsonwrite(HOME/"bench.json",dict(options=rows,batch=chosen["batch"],graph=chosen["graph"]))


def fit(seed,n,loss,dev,choice):
    from trainer_step import Step
    from riskS import objective
    bs=choice["batch"]
    nv=len(dev["actual"])
    with watch("train",n*EPOCHS,seed=seed,batch=bs):
        net=learner(seed)
        step=Step(net,loss,(torch.arange(bs,device="cuda"),),LR,graph=choice["graph"])
        rng=torch.Generator(device="cuda").manual_seed(2605490+seed)
        history=[]
        best=float("inf")
        for epoch in range(EPOCHS):
            net.train()
            curve=torch.empty(n//bs,device="cuda")
            torch.cuda.synchronize()
            start=time.monotonic()
            for i,k in enumerate(torch.randperm(n,device="cuda",generator=rng).split(bs)):
                curve[i]=step((k,),(epoch+i*bs/n)/EPOCHS)
            torch.cuda.synchronize()
            sec=time.monotonic()-start
            net.eval()
            with torch.no_grad():
                score=torch.stack([objective(net,dev,b) for b in torch.arange(nv,device="cuda").split(bs)]).mean()
                assert score.isfinite() and curve.isfinite().all()
            metric=float(score)
            history.append(dict(epoch=epoch+1,dev=metric,train=float(curve.mean()),seconds=sec,rate=n/sec))
            if metric<best:
                weights={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                best=metric
                selected=epoch+1
            if epoch%5==0:
                print("FIT",seed,history[-1],flush=True)
        f=HOME/"weights"/f"model_{seed}.pt"
        digest=checkpoint(f,weights)
        jsonwrite(f.with_suffix(".json"),dict(seed=seed,lr=LR,epochs=EPOCHS,batch=bs,graph=choice["graph"],
                  history=history,best=best,selected=selected,parameters=sum(p.numel() for p in net.parameters()),sha=digest))


def main():
    with watch("input"):
        boot((101,))
        from riskS import objective
        train,meta=dataset("train")
        dev,val=dataset("dev")
        n=len(train["actual"])
        assert n==4096 and len(dev["actual"])==1024
    loss=lambda model,i:objective(model,train,i)
    if sys.argv[1]=="bench":
        bench(loss,n)
        jsonwrite(HOME/"inputs.json",dict(train=meta,dev=val))
    elif sys.argv[1]=="train":
        assert jsonread(HOME/"inputs.json")==dict(train=meta,dev=val)
        choice=jsonread(HOME/"bench.json")
        for seed in claim("risk_train",[(s,s) for s in SEEDS]):
            fit(seed,n,loss,dev,choice)
            gc.collect()
    else:
        raise ValueError(sys.argv[1])


if __name__=="__main__":
    main()
