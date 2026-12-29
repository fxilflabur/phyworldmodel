"""Train paired time Transformers with deterministic indices and development selection."""
import gc
import sys
import time
import numpy as np
import torch

from common import ROOT, RECEIPT, SEEDS, timed, sync, runtime, sha, write, read, cat, LOG
from gather25 import PARTS, name, BATCH
from model25 import LiftTransformer, loss
from trainer_step import Step

EPOCHS = 32
LR = .0016
BATCHES = (16,32,64)
DATA = ROOT / "private" / "observed"
WEIGHTS = ROOT / "private" / "weights"


def dataset(split):
    items = []
    for i in range(PARTS[split]):
        key = name(split,i)
        record = read(DATA/(key+".json"))
        path = DATA/(key+".pt")
        assert record["split"] == split and record["start"] == BATCH*i
        assert record["families"] == BATCH and record["sha"] == sha(path)
        items.append(torch.load(path,map_location="cpu",weights_only=True))
    packed = cat(items)
    n = PARTS[split]*2*BATCH
    assert all(len(v)==n and torch.isfinite(v).all() for v in packed.values())
    return {k:v.to("cuda") for k,v in packed.items()}, n


def create(seed):
    torch.manual_seed(250000+seed)
    return LiftTransformer().cuda()


def benchmark(train,n):
    order = torch.randperm(n,device="cuda",generator=torch.Generator(device="cuda").manual_seed(252525))[:1536]
    rows = []
    for bs in BATCHES:
        row = dict(batch=bs)
        for graph in (False, True):
            net = create(101)
            ix = order.split(bs)
            mode = "graph" if graph else "eager"
            trace = torch.empty(len(ix),device="cuda")
            with timed("measure_"+mode,len(order),batch=bs):
                step = Step(net, lambda model,i:loss(model,train,i), (ix[0],), LR, graph=graph)
                for j,batch in enumerate(ix):
                    if j*bs == 384:
                        sync()
                        start = time.monotonic()
                    trace[j] = step((batch,),j/len(ix))
                sync()
                steady = time.monotonic()-start
            values = trace.double().cpu().numpy()
            assert np.isfinite(values).all()
            row[mode] = dict(seconds=steady,rate=1152/steady,examples=1152,warm=384,
                             peak_mib=LOG[-1]["peak_mib"],total=LOG[-1]["seconds"],trace=values.tolist())
            del net, step
            gc.collect()
        eager,graph = (np.asarray(row[k]["trace"]) for k in ("eager","graph"))
        row["relative"] = float(np.abs(eager-graph).mean()/np.abs(eager).mean())
        row["mode"] = "graph" if row["relative"]<.005 and row["graph"]["rate"]>1.02*row["eager"]["rate"] else "eager"
        row["rate"] = row[row["mode"]]["rate"]
        print("TRIAL",bs,row["mode"],row["rate"],row["relative"],flush=True)
        rows.append(row)
    choice = max(rows,key=lambda r:r["rate"])
    write(RECEIPT/"benchmark.json",dict(trials=rows,choice={k:choice[k] for k in ("mode","batch","rate")}))


def fit(seed,train,n,dev,nv,choice):
    bs = choice["batch"]
    assert seed in SEEDS and n%bs==0 and nv%bs==0 and bs in BATCHES
    net = create(seed)
    ids = torch.arange(bs,device="cuda")
    step = Step(net,lambda model,i:loss(model,train,i),(ids,),LR,graph=choice["mode"]=="graph")
    samples = torch.Generator(device="cuda").manual_seed(93025+seed)
    validation = torch.arange(nv,device="cuda").split(bs)
    curve = []
    best = float("inf")
    for epoch in range(EPOCHS):
        net.train()
        trace = torch.empty(n//bs,device="cuda")
        sync()
        start = time.monotonic()
        for j,batch in enumerate(torch.randperm(n,generator=samples,device="cuda").split(bs)):
            trace[j] = step((batch,),(epoch+j*bs/n)/EPOCHS)
        sync()
        elapsed = time.monotonic()-start
        net.eval()
        # Match deployed FP32 attention on the same fixed-precision input representation.
        with torch.no_grad():
            val = float(torch.stack([loss(net,dev,i) for i in validation]).mean())
        v = float(trace.mean())
        if not np.isfinite(val+v):
            raise RuntimeError("non-finite objective")
        curve.append(dict(epoch=epoch+1,train=v,dev=val,fit_s=elapsed,rate=n/elapsed))
        if val<best:
            best, selected = val, epoch+1
            state = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        if epoch%4==0 or epoch+1==EPOCHS:
            print("EPOCH",seed,curve[-1],flush=True)
    WEIGHTS.mkdir(exist_ok=True)
    out = WEIGHTS / f"lift_{seed}.pt"
    with out.open("xb") as f:
        torch.save(state,f)
    record = dict(seed=seed,train=n,dev=nv,batch=bs,lr=LR,epochs=EPOCHS,mode=choice["mode"],sha=sha(out),
                  parameters=sum(p.numel() for p in net.parameters()),best=best,selected=selected,curve=curve)
    write(WEIGHTS / f"lift_{seed}.json",record)
    print("BEST",seed,selected,best,record["sha"],flush=True)


def trained(seed):
    assert seed in SEEDS
    out = WEIGHTS / f"lift_{seed}.pt"
    meta = read(WEIGHTS/f"lift_{seed}.json")
    if meta["seed"]!=seed or meta["sha"]!=sha(out):
        raise RuntimeError("wrong learned operator")
    net = LiftTransformer()
    net.load_state_dict(torch.load(out,map_location="cpu",weights_only=True),strict=True)
    return net.eval().requires_grad_(False).cuda()


if __name__=="__main__":
    with timed("setup"):
        app = runtime()
    with timed("input"):
        train,n = dataset("fit")
        dev,nv = dataset("dev")
        dev["features"] = dev["features"].float()
    if sys.argv[1]=="bench":
        benchmark(train,n)
    else:
        choice = read(ROOT/"records"/sys.argv[1]/"benchmark.json")["choice"]
        for item in sys.argv[2:]:
            with timed("train",n*EPOCHS,batch=choice["batch"],seed=int(item)):
                fit(int(item),train,n,dev,nv,choice)
            gc.collect()
