"""Train the new temporal and graph Transformer without modifying the parent code."""
import gc,sys,time
import torch
from frozen import WORK,ROOT,RECEIPT,runtime,SEEDS,timed,write,sha,read,sync


def train(mode):
    with timed("inputs"):
        app=runtime()
        from train import dataset,snapshot
        from trainer_step import Step
        from writeback import Recovery,objective
        tr,n=dataset(WORK/"fit","fit")
        val,nv=dataset(WORK/"dev","cal")
    epochs,lr=26,.0013
    assert (n,nv)==(3072,512)
    def fresh(seed):
        torch.manual_seed(227300+seed)
        return Recovery().cuda()
    batchloss=lambda m,i:objective(m,tr,i)
    if mode=="pilot":
        trials=[]
        for bs in (32,64,128):
            x=torch.randperm(n,device="cuda",generator=torch.Generator(device="cuda").manual_seed(252317))[:22*bs]
            trace=[]
            for graph in (False,True):
                model=fresh(101)
                seq=torch.empty(22,device="cuda")
                with timed("train_bench",bs*22,batch=bs,graph=graph):
                    step=Step(model,batchloss,(x[:bs],),lr,graph=graph)
                    for j,k in enumerate(x.split(bs)):
                        if j==6:
                            sync()
                            t=time.monotonic()
                        seq[j]=step((k,),j/22.)
                    sync()
                    seconds=time.monotonic()-t
                assert seq.isfinite().all()
                trace.append(seq.clone())
                rel=float((trace[0]-seq).abs().sum()/trace[0].abs().sum())
                trials.append(dict(batch=bs,graph=graph,trace=seq.cpu().tolist(),rate=16*bs/seconds,relative=rel,
                                   seconds=seconds,peak=torch.cuda.max_memory_allocated()/1048576))
                print("BENCH",bs,graph,rel,trials[-1]["rate"],flush=True)
                del step,model
                gc.collect()
        choice=max([q for q in trials if q["relative"]<.005],key=lambda q:q["rate"])
        write(RECEIPT/"benchmark.json",dict(trials=trials,choice=choice))
        return
    assert mode=="train"
    benchmark=read(ROOT/"records/r_bench/benchmark.json")["choice"]
    bs=benchmark["batch"]
    assert n%bs==0 and nv%bs==0
    for seed in SEEDS:
        with timed("fit",n*epochs,batch=bs,seed=seed):
            best=float("inf")
            net=fresh(seed)
            step=Step(net,batchloss,(torch.arange(bs,device="cuda"),),lr,graph=benchmark["graph"])
            gen=torch.Generator(device="cuda").manual_seed(749800+seed)
            curve=[]
            for e in range(epochs):
                net.train()
                train=torch.empty(n//bs,device="cuda")
                sync()
                t=time.monotonic()
                for i,ix in enumerate(torch.randperm(n,device="cuda",generator=gen).split(bs)):
                    train[i]=step((ix,),(e+i*bs/n)/epochs)
                sync()
                duration=time.monotonic()-t
                net.eval()
                with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
                    scores=torch.stack([objective(net,val,v) for v in torch.arange(nv,device="cuda").split(bs)])
                    assert scores.isfinite().all() and train.isfinite().all()
                    metric=float(scores.mean())
                curve.append(dict(epoch=e+1,train=float(train.mean()),dev=metric,seconds=duration,rate=n/duration))
                if metric<best:
                    state=snapshot(net)
                    best=metric
                    chosen=e+1
                if e%5==0:
                    print("FIT",seed,e+1,round(curve[-1]["train"],5),round(metric,5),flush=True)
            f=WORK/f"recovery_{seed}.pt"
            with f.open("xb") as fp:
                torch.save(state,fp)
            write(RECEIPT/f"fit_{seed}.json",dict(seed=seed,curve=curve,selected=chosen,best=best,batch=bs,
                  graph=benchmark["graph"],sha=sha(f),parameters=sum(p.numel() for p in net.parameters())))
            print("FIT_OK",seed,chosen,best,flush=True)
            del net,step
            gc.collect()


if __name__=="__main__":
    train(sys.argv[1])
