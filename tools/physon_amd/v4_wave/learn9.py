"""Teacher-generated crops for supervised subpixel tracking. Rollouts always crop from predictions."""
import gc
import torch
from torch.nn import functional as F
import numpy as np
import core32 as C
from gate32 import R,S,read,digest
from train4 import precision
from training import Step,benchmark
from world4 import strict
from tracker9 import VisualTracker
from camera9 import MODES,SEQ,patches
from raster9 import captured
from paper import load


LR=.0015
EPOCHS=9


@torch.no_grad()
def collect(group,n):
    strict()
    pool={}
    logs=[]
    for i in range(0,n,32):
        t=C.now()
        d=load(group,i,32)
        mid=C.now()
        key=2026129200+10000*int(group=="dev")+i
        images,mask=captured(d["x"],key)
        rendered=C.now()
        rng=torch.Generator(device=d["x"].device).manual_seed(782001+i)
        tape=[]
        target=[]
        for j,image in enumerate(images):
            true=d["x"][:,image.frame]
            # Train a search window with perturbed centres, not privileged centres at test time.
            perturb=torch.randn(true.shape,device=true.device,generator=rng)*(.025+.010*j)
            anchor=true if j==0 else true+perturb.clamp(-.12,.12)
            tape.append(patches(anchor,image))
            target.append(true-anchor)
        data={k:torch.stack([a[k] for a in tape],1).half() for k in tape[0]}
        data.update(target=torch.stack(target,1),visible=mask)
        for k,v in data.items():
            if k not in pool:
                pool[k]=v.new_empty(n,*v.shape[1:])
            pool[k][i:i+32].copy_(v)
        logs.append(dict(start=i,load=mid-t,render=rendered-mid,patch=C.now()-rendered))
        del d,tape,data,images,mask
    return pool,dict(n=n,frames=n*5,shots=logs,bytes=sum(v.numel()*v.element_size() for v in pool.values()))


def loss(net,z,ids,mode):
    keys=("pixels","phase","offset","flux")
    a={k:z[k][ids] for k in keys}
    results=net([{k:a[k][:,i] for k in keys} for i in range(5)],mode)
    true=z["target"][ids,1:]
    eligible=z["visible"][ids,1:]&net.access[MODES.index(mode)].bool()
    visible=eligible.any(-1)
    dx=torch.stack([v[0] for v in results],1)
    logits=torch.stack([v[1] for v in results],1)
    err=(dx-true)*400.
    score=((1.+err.square()).sqrt()-1.).mean(-1)
    return (score*visible).sum()/visible.sum().clamp_min(1)+.18*F.binary_cross_entropy_with_logits(logits,visible.float())


def make(seed):
    torch.manual_seed(91000+seed)
    return VisualTracker().cuda()


def profile():
    data,cache=collect("fit",128)
    precision()
    z=[]
    order=torch.randperm(128,device="cuda",generator=torch.Generator(device="cuda").manual_seed(378))
    for b in (4,8,16):
        torch.cuda.empty_cache()
        batches=[(i,) for i in order.split(b)]
        a=benchmark(lambda:make(101),lambda net,i:loss(net,data,i,"VD"),batches,LR,warm=32//b,reps=96//b)
        print("CAM",b,a["selected"],a[a["selected"]]["rate"],a[a["selected"]]["peak_MiB"],flush=True)
        z.append(a)
    v=max(z,key=lambda r:r[r["selected"]]["rate"])
    return dict(batch=v["eager"]["batch"],graph=v["selected"]=="graph",trials=z,work_units=192*len(z),cache=cache)


def train(seed):
    assert not (R/"lock.json").exists()
    cfg=read(R/"pilot/probe9_101.json")["result"]["train"]
    bs=cfg["batch"]
    start=C.now()
    tr,x=collect("fit",512)
    dev,y=collect("dev",64)
    precision()
    info={}
    ready=C.now()
    for m in range(4):
        mode=MODES[(m+seed)%4]
        model=make(seed)
        order=torch.Generator(device="cuda").manual_seed(seed+92000)
        def fn(net,idx):
            return loss(net,tr,idx,mode)
        step=Step(model,fn,(torch.arange(bs,device="cuda"),),LR,graph=cfg["graph"])
        curve=[]
        best=float("inf")
        total=0.
        for ep in range(EPOCHS):
            model.train()
            t=C.now()
            costs=torch.empty(512//bs,device="cuda")
            for j,idx in enumerate(torch.randperm(512,generator=order,device="cuda").split(bs)):
                costs[j]=step((idx,),(ep+j*bs/512)/EPOCHS)
            total+=C.now()-t
            model.eval()
            with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
                value=float(torch.stack([loss(model,dev,ix,mode) for ix in torch.arange(64,device="cuda").split(bs)]).mean())
            avg=float(costs.mean())
            assert np.isfinite(value+avg)
            curve.append(dict(epoch=ep+1,dev=value,train=avg,compute_s=total))
            if value<best:
                best=value
                picked=ep+1
                state=C.cpu_state(model)
        dest=S/f"models/cam{mode}_{seed}.pt"
        C.store(dest,state)
        info[mode]=dict(hash=digest(dest),curve=curve,choice=picked,best=best,rate=EPOCHS*512/total,
                        params=sum(p.numel() for p in model.parameters()))
        print("TRACKER",seed,mode,best,info[mode]["rate"],flush=True)
        del step,model
        gc.collect()
    return dict(seed=seed,fit=x,dev=y,batch=bs,graph=cfg["graph"],lr=LR,epochs=EPOCHS,models=info,
                work_units=4*512*EPOCHS,prep_s=ready-start,seconds=C.now()-start)
