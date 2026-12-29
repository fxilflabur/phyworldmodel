"""Fine-tune causal repeat detection with reliability and loss of view; fit no test labels."""
import sys,time,gc
import torch
from parent_s import WORK,ROOT,RECEIPT,runtime,SEEDS,write,read,timed,sync,sha

PLAN={"pilot":["base","noise","occluded"],
      "train":(["noise","base","noise","occluded","noise","base","noise","noise"]*4),
      "dev":["base","noise","noise","occluded"],"calibrate":["base","noise"]*4}
BATCH=32
EPOCHS=10


def adapted(seed,hashes=None,device="cuda"):
    from stream21 import Repeat
    net=Repeat()
    f=WORK/f"noise_{seed}.pt"
    expect=hashes[f.name] if hashes else read(ROOT/"records/s_fit"/f"fit_{seed}.json")["sha"]
    assert sha(f)==expect
    net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True),strict=True)
    return net.to(device).eval().requires_grad_(False)


@torch.no_grad()
def collect(ap,stage):
    from sense_s import make_record
    path=WORK/stage
    path.mkdir(parents=True)
    data=[]
    for j,condition in enumerate(PLAN[stage]):
        s=101 if stage=="pilot" else SEEDS[(j+j//8)%8]
        app=ap[s]
        k=j*BATCH
        with timed("sensor_"+stage,BATCH*8,seed=s,panel=condition,start=k):
            z=make_record(app,stage,condition,k,BATCH)
            assert all(v.isfinite().all() for v in z.values())
        with timed("write_cache",BATCH*8):
            f=path/f"sig_{j:03d}.pt"
            with f.open("xb") as fp:
                torch.save({name:v.cpu() for name,v in z.items()},fp)
            data.append(dict(name=f.name,sha=sha(f),condition=condition,start=k,n=BATCH,seed=s))
        print("ACQUIRED",stage,j,s,condition,flush=True)
    write(path/"manifest.json",dict(items=data,stage=stage,split="fit" if stage=="train" else "cal"))


def train(mode):
    with timed("input"):
        app=runtime()
        from weights import trained
        from train import dataset,snapshot
        from trainer_step import Step
        from stream21 import objective
        data,n=dataset(WORK/"train","fit")
        val,nv=dataset(WORK/"dev","cal")
    lr=.00055
    loss=lambda net,i:objective(net,data,i)
    model=lambda seed:trained("repeat",seed).train().requires_grad_(True)
    if mode=="bench":
        choices=[]
        for size in (32,64,128):
            x=torch.randperm(n,device="cuda",generator=torch.Generator(device="cuda").manual_seed(252321))[:22*size]
            paired=[]
            for graph in (False,True):
                net=model(101)
                with timed("benchmark",len(x),bs=size,graph=graph):
                    st=Step(net,loss,(x[:size],),lr,graph=graph)
                    trace=torch.empty(22,device="cuda")
                    for j,i in enumerate(x.split(size)):
                        if j==6:
                            sync()
                            start=time.monotonic()
                        trace[j]=st((i,),j/22)
                    sync()
                    seconds=time.monotonic()-start
                assert trace.isfinite().all()
                paired.append(trace)
                rel=float(abs(trace-paired[0]).sum()/paired[0].abs().sum())
                choices.append(dict(bs=size,graph=graph,rate=size*16/seconds,seconds=seconds,trace=trace.tolist(),
                                    difference=rel,peak=torch.cuda.max_memory_allocated()/1048576))
                print("THROUGHPUT",size,graph,rel,choices[-1]["rate"])
                del net,st
                gc.collect()
        choice=max([q for q in choices if q["difference"]<.005],key=lambda q:q["rate"])
        write(RECEIPT/"benchmark.json",dict(trials=choices,choice=choice))
        return
    assert mode=="fit"
    cfg=read(ROOT/"records/s_bench/benchmark.json")["choice"]
    bs=cfg["bs"]
    assert n%bs==nv%bs==0
    for seed in SEEDS:
        with timed("fit",n*EPOCHS,seed=seed,bs=bs):
            net=model(seed)
            gen=torch.Generator(device="cuda").manual_seed(252365+seed)
            st=Step(net,loss,(torch.arange(bs,device="cuda"),),lr,graph=cfg["graph"])
            best=float("inf")
            curve=[]
            for e in range(EPOCHS):
                net.train()
                values=torch.empty(n//bs,device="cuda")
                sync()
                start=time.monotonic()
                for j,i in enumerate(torch.randperm(n,generator=gen,device="cuda").split(bs)):
                    values[j]=st((i,),(e+j*bs/n)/EPOCHS)
                sync()
                seconds=time.monotonic()-start
                net.eval()
                with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
                    dev=torch.stack([objective(net,val,i) for i in torch.arange(nv,device="cuda").split(bs)])
                assert dev.isfinite().all() and values.isfinite().all()
                score=float(dev.mean())
                curve.append(dict(epoch=e+1,train=float(values.mean()),dev=score,seconds=seconds,rate=n/seconds))
                if score<best:
                    best=score
                    saved=snapshot(net)
                    chosen=e+1
            f=WORK/f"noise_{seed}.pt"
            with f.open("xb") as fp:
                torch.save(saved,fp)
            write(RECEIPT/f"fit_{seed}.json",dict(seed=seed,sha=sha(f),curve=curve,bs=bs,graph=cfg["graph"],selected=chosen,
                  best=best,parameters=sum(x.numel() for x in net.parameters())))
            print("FIT",seed,chosen,best,flush=True)
            del net,st
            gc.collect()


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="pilot":
        collect({101:runtime()},"pilot")
    elif mode=="generate":
        apps={s:runtime(s) for s in SEEDS}
        for k in ("train","dev","calibrate"):
            collect(apps,k)
    else:
        train(mode)
