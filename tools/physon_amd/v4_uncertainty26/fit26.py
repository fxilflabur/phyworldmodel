"""Shared parent seeds, independent neural training seeds, fixed validation criterion."""
import time
import sys
import gc
import torch
from setup26 import ROOT,SEEDS,boot,sync,watch,jsonwrite,jsonread,claim,checkpoint,sha

EPOCHS=32
LR=.0014
FOLDER=ROOT/"models26"
NEXT=ROOT/"models26b"


def dataset(stage):
    from prepare26 import tasks
    rows=[]
    evidence={}
    for key,(split,j,n) in tasks(64,stage.endswith("2")):
        if stage!=split:
            continue
        f=ROOT/"input"/stage/(key+".pt")
        info=jsonread(f.with_suffix(".json"))
        assert info["sha"]==sha(f) and info["batch"]==2*n
        rows.append(torch.load(f,map_location="cpu",weights_only=True))
        evidence[key]=info
    d={k:torch.cat([r[k] for r in rows]).cuda() for k in rows[0]}
    return d,evidence


def learner(seed,second=False):
    from transformer26 import Inverse26
    torch.manual_seed((261900 if second else 260900)+seed)
    return Inverse26().cuda()


def benchmark(n,loss):
    from trainer_step import Step
    trials=[]
    batches=3072
    order=torch.randperm(n,device="cuda",generator=torch.Generator(device="cuda").manual_seed(261011))[:batches]
    for bs in (32,64,128):
        reference=None
        for graph in (False,True):
            model=learner(101)
            steps=batches//bs
            result=torch.empty(steps,device="cuda")
            with watch("optimizer_bench",batches,batch=bs,graph=graph):
                step=Step(model,loss,(order[:bs],),LR,graph=graph)
                for j,ix in enumerate(order.split(bs)):
                    if j==steps//4:
                        sync()
                        start=time.monotonic()
                    result[j]=step((ix,),j/steps)
                sync()
                secs=time.monotonic()-start
            assert result.isfinite().all()
            if reference is None:
                reference=result.clone()
            rel=float((result-reference).abs().sum()/reference.abs().sum())
            row=dict(batch=bs,graph=graph,rate=(batches*3//4)/secs,seconds=secs,relative=rel,
                     peak_mib=torch.cuda.max_memory_allocated()/1048576)
            print("BENCH",row,flush=True)
            trials.append(dict(row,trace=result.cpu().tolist()))
            del step,model
            gc.collect()
    ok=[v for v in trials if v["relative"]<.005]
    fastest=max(ok,key=lambda r:r["rate"])
    jsonwrite(FOLDER/"benchmark.json",dict(choice={k:fastest[k] for k in ("batch","graph","rate")},runs=trials))


def fit(seed,n,loss,valid,geo,second=False):
    folder=NEXT if second else FOLDER
    from trainer_step import Step
    from transformer26 import objective
    choice=jsonread(FOLDER/"benchmark.json")["choice"]
    bs=choice["batch"]
    nv=len(valid["field"])
    assert n%bs==0 and nv%bs==0
    with watch("fit",n*EPOCHS,batch=bs,seed=seed):
        net=learner(seed,second)
        step=Step(net,loss,(torch.arange(bs,device="cuda"),),LR,graph=choice["graph"])
        rand=torch.Generator(device="cuda").manual_seed(260012+seed)
        best=float("inf")
        curve=[]
        for ep in range(EPOCHS):
            net.train()
            results=torch.empty(n//bs,device="cuda")
            sync()
            start=time.monotonic()
            for j,ix in enumerate(torch.randperm(n,device="cuda",generator=rand).split(bs)):
                results[j]=step((ix,),(ep+j*bs/n)/EPOCHS)
            sync()
            secs=time.monotonic()-start
            net.eval()
            with torch.no_grad():
                dev=torch.stack([objective(net,valid,geo,i) for i in torch.arange(nv,device="cuda").split(bs)])
                assert results.isfinite().all() and dev.isfinite().all()
                score=float(dev.mean())
            curve.append(dict(epoch=ep+1,train=float(results.mean()),dev=score,seconds=secs,rate=n/secs))
            if score<best:
                selected={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                best=score
                best_at=ep+1
            if ep%5==0 or ep+1==EPOCHS:
                print("TRAIN",seed,curve[-1],flush=True)
        digest=checkpoint(folder/f"inverse_{seed}.pt",selected)
        net.load_state_dict(selected)
        aggregate=[]
        with torch.no_grad():
            for i in torch.arange(nv,device="cuda").split(bs):
                data={k:v[i] for k,v in valid.items()}
                g={k:v[data["kind"]] for k,v in geo.items()}
                mu,sd,logits=net(data,g)
                p=logits.sigmoid()
                gt=data["gap"].float()
                was=data["bond"][...,0].float()
                aggregate.append(torch.stack([g["vn"].sum(),g["ve"].sum(),
                    ((data["node"][...,0].float()-data["field"]).square()*g["vn"]).sum(),
                    ((mu-data["field"]).square()*g["vn"]).sum(),
                    ((was-gt).square()*g["ve"]).sum(),((p-gt).square()*g["ve"]).sum(),
                    (((was>=.45)!=gt)&g["ve"]).sum(),(((p>=.45)!=gt)&g["ve"]).sum()]))
        stats=torch.stack(aggregate).double().sum(0).cpu().tolist()
        print("DEV",seed,stats,flush=True)
        jsonwrite(folder/f"fit_{seed}.json",dict(seed=seed,sha=digest,curve=curve,best=best,selected=best_at,
             batch=bs,graph=choice["graph"],lr=LR,dev=stats,parameters=sum(p.numel() for p in net.parameters())))


def load(seed,device,weights=None,second=False):
    folder=NEXT if second else FOLDER
    from transformer26 import Inverse26
    path=folder/f"inverse_{seed}.pt"
    digest=weights[path.name] if weights else jsonread(folder/f"fit_{seed}.json")["sha"]
    if sha(path)!=digest:
        raise ValueError("Wrong posterior weights")
    net=Inverse26()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net.to(device).eval().requires_grad_(False)


def main():
    second=sys.argv[1].endswith("2")
    suffix="2" if second else ""
    folder=NEXT if second else FOLDER
    with watch("inputs"):
        boot()
        from transformer26 import training_geometry,objective
        training,train_info=dataset("train"+suffix)
        valid,dev_info=dataset("dev"+suffix)
        n=len(training["field"])
        assert (n,len(valid["field"]))==(4096,1024)
        geo=training_geometry()
        loss=lambda model,i:objective(model,training,geo,i)
    if sys.argv[1]=="bench"+suffix:
        jsonwrite(folder/"inputs.json",dict(train=train_info,dev=dev_info))
        if not second:
            benchmark(n,loss)
    elif sys.argv[1]=="train"+suffix:
        assert jsonread(folder/"inputs.json")==dict(train=train_info,dev=dev_info)
        for seed in claim("training"+suffix,[(str(s),s) for s in SEEDS]):
            fit(seed,n,loss,valid,geo,second)
            gc.collect()
    else:
        raise ValueError(sys.argv[1])


if __name__=="__main__":
    main()
