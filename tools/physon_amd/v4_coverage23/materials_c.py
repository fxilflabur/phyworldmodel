"""Paired FT10 material training. No changes to the temporal Transformer, constraints or definitions."""
import sys,os,copy,time,gc
from pathlib import Path
import numpy as np
import torch

VERSION="3e6234ccf40324201ca8e5e5bec2ff59436fceb2210b51ef3a776ab9e1ad83ce"
BASE=Path(os.environ["FT_ROOT"])
P=Path(os.environ.get("FT_BASE",BASE/"bundles"/VERSION[:16]))
sys.path.insert(0,str(P))
from common import ROOT,RECEIPT,SEEDS,runtime,solid,sync,timed,sha,write,numpy,read,save
assert __debug__ and sha(P/"sources.json")==VERSION
for name,h in read(P/"sources.json").items():
    assert sha(P/name)==h
WORK=ROOT/"private/coverage"
HERE_C=Path(__file__).resolve().parent
N=32768
EPOCHS=42
LR=.0012
ARMS=("narrow","broad")
SPACE=2026122926
SKY=np.array([[.95,.98],[.10,.02]])


def population(stage,arm,n):
    assert stage in ("fit","dev","bench")
    rng=np.random.default_rng([SPACE,("fit","dev","bench").index(stage),202])
    original=rng.uniform([[.04,.66],[.72,.22]],[[.25,.96],[.96,.50]],size=(n,2,2))
    if arm=="narrow":
        return original.astype(np.float32)
    assert arm=="broad"
    candidates=rng.uniform(size=(2*n,2,2))
    distance=np.abs(candidates[:,:,None,:]-SKY[None,None,:,:]).max(-1).min((1,2))
    accepted=candidates[distance>=.035]
    idx=np.arange(n)%3!=0
    original[idx]=accepted[:int(idx.sum())]
    assert np.abs(original[:,:,None,:]-SKY[None,None,:,:]).max(-1).min()>=.035
    return original.astype(np.float32)


def evaluate_input(group,start,n):
    assert group in ("base","cross","pilot")
    pairs=[]
    heights=[]
    for k in range(start,start+n):
        rng=np.random.default_rng([SPACE,("base","cross","pilot").index(group),897,k])
        if group=="base":
            x=rng.uniform([[.04,.66],[.72,.22]],[[.25,.96],[.96,.50]])
        else:
            x=rng.uniform([[.75,.68],[.04,.02]],[[.99,.99],[.24,.20]])
        pairs.append(x)
        heights.append(rng.uniform(4.35,5.65))
    return np.array(pairs,np.float32),np.array(heights,np.float64)


def network(app,arm,hashes=None):
    net=solid(app)
    if arm=="original":
        return net
    if arm not in ARMS:
        raise ValueError(arm)
    f=WORK/f"{arm}_{app.seed}.pt"
    expected=hashes[f.name] if hashes else read(ROOT/"records/c_fit"/f"{arm}_{app.seed}.json")["sha"]
    if sha(f)!=expected:
        raise RuntimeError("Incorrect material weights")
    out=copy.deepcopy(net)
    out.material.load_state_dict(torch.load(f,map_location="cpu",weights_only=True),strict=True)
    for k,v in net.state_dict().items():
        if not k.startswith("material."):
            assert torch.equal(out.state_dict()[k],v)
    return out.eval().requires_grad_(False)


def sample(arm,stage,n):
    from bodies10 import truth_table
    x=torch.tensor(population(stage,arm,n),device="cuda")
    y=truth_table(x)
    return x,y


def loss(pred,true):
    a=pred-true
    return ((a[...,0]/15.)**2+(a[...,1]/.03)**2+(a[...,2]/50.)**2+
           (a[...,3]/2.)**2+(a[...,4]/.22)**2).mean()


class Batch:
    def __init__(self,model,x,y,bs,graph):
        self.model=model
        self.x,self.y=x,y
        self.opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.0001,fused=True)
        self.ix=torch.arange(bs,device="cuda")
        self.graph=None
        if graph:
            s=torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(4):
                    self.backward()
            torch.cuda.current_stream().wait_stream(s)
            self.graph=torch.cuda.CUDAGraph()
            self.opt.zero_grad(set_to_none=True)
            with torch.cuda.graph(self.graph):
                self.static=self.backward()

    def backward(self):
        self.opt.zero_grad(set_to_none=True)
        error=loss(self.model(self.x[self.ix]),self.y[self.ix])
        error.backward()
        return error.detach()

    def run(self,ids,progress):
        self.ix.copy_(ids)
        if self.graph is not None:
            self.graph.replay()
            value=self.static
        else:
            value=self.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(),2.,foreach=True)
        self.opt.param_groups[0]["lr"]=LR*(.005+.995*.5*(1.+np.cos(np.pi*progress)))
        self.opt.step()
        return value


def bench():
    app=runtime()
    x,y=sample("broad","bench",N)
    trials=[]
    for bs in (256,512,1024):
        ix=torch.randperm(N,generator=torch.Generator(device="cuda").manual_seed(SPACE),device="cuda")
        results=[]
        for graph in (False,True):
            net=copy.deepcopy(solid(app).material).train().requires_grad_(True)
            trace=torch.empty(32,device="cuda")
            with timed("material_bench",bs*32,batch=bs,graph=graph):
                learner=Batch(net,x,y,bs,graph)
                for j,ids in enumerate(ix[:bs*32].split(bs)):
                    if j==8:
                        sync()
                        start=time.monotonic()
                    trace[j]=learner.run(ids,j/32.)
                sync()
                elapsed=time.monotonic()-start
            results.append(trace)
            assert torch.isfinite(trace).all()
            rel=float((trace-results[0]).abs().sum()/results[0].abs().sum())
            trials.append(dict(bs=bs,graph=graph,loss=trace.tolist(),rate=24*bs/elapsed,seconds=elapsed,
                               peak=torch.cuda.max_memory_allocated()/1048576,difference=rel))
            print("BENCH",bs,graph,rel,trials[-1]["rate"],flush=True)
            del learner,net
            gc.collect()
    choice=max((r for r in trials if r["difference"]<.002),key=lambda q:q["rate"])
    write(RECEIPT/"benchmark.json",dict(choice=choice,trials=trials))


def train():
    WORK.mkdir()
    choice=read(ROOT/"records/c_bench/benchmark.json")["choice"]
    app=runtime()
    bs=choice["bs"]
    train={k:sample(k,"fit",N) for k in ARMS}
    dev=sample("broad","dev",4096)
    assert N%bs==0
    for seed in SEEDS:
        if seed!=101:
            app=runtime(seed)
        for arm in ARMS:
            with timed("material_train",N*EPOCHS,batch=bs,arm=arm,seed=seed):
                net=copy.deepcopy(solid(app).material).train().requires_grad_(True)
                learner=Batch(net,*train[arm],bs,choice["graph"])
                gen=torch.Generator(device="cuda").manual_seed(717000+seed)
                best=float("inf")
                curve=[]
                for e in range(EPOCHS):
                    values=torch.empty(N//bs,device="cuda")
                    net.train()
                    sync()
                    start=time.monotonic()
                    for i,ix in enumerate(torch.randperm(N,generator=gen,device="cuda").split(bs)):
                        values[i]=learner.run(ix,(e+i*bs/N)/EPOCHS)
                    sync()
                    duration=time.monotonic()-start
                    net.eval()
                    with torch.no_grad():
                        score=float(loss(net(dev[0]),dev[1]))
                    avg=float(values.mean())
                    assert np.isfinite(avg+score)
                    if score<best:
                        best=score
                        chosen=e+1
                        state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                    curve.append(dict(epoch=e+1,train=avg,dev=score,seconds=duration,rate=N/duration))
                f=WORK/f"{arm}_{seed}.pt"
                with f.open("xb") as fp:
                    torch.save(state,fp)
                write(RECEIPT/f"{arm}_{seed}.json",dict(arm=arm,seed=seed,sha=sha(f),best=best,selected=chosen,
                      graph=choice["graph"],batch=bs,parameters=sum(v.numel() for v in net.parameters()),curve=curve))
                print("MATERIAL",arm,seed,chosen,best,flush=True)
                del net,learner
                gc.collect()


if __name__=="__main__":
    if sys.argv[1]=="bench":
        bench()
    elif sys.argv[1]=="fit":
        train()
    else:
        raise SystemExit("Choose bench or fit")
