"""Learn the 3-D response from non-test simulations, not from the confirmation panel."""
from statistics import mean
import gc
import numpy as np
import torch
from torch.nn import functional as F
import core32 as C
from gate32 import W,S,R,digest,read,persist
from world4 import strict
from bodies10 import Mesh3,cases,model_inputs,truth_table,reference_response,gather,ids,STEPS,DT
from dynamics10 import evolve
from material10 import VolumeTransformer
from training import Step,benchmark
from train4 import precision
from pilot7 import elapsed

LR=.002
EPOCHS=22


@torch.no_grad()
def prepare_cache(m):
    logs=[]
    for group,n in (("dev",64),("fit",512)):
        for i in range(0,n,64):
            d=cases(m,group,i,64)
            y,stats=elapsed(lambda:evolve(m,model_inputs(d),capture=True))
            pairs=ids(m,d)[0]
            table=truth_table(d["materials"])
            # These teacher responses serve only as learning targets on matched geometry.
            hist=torch.stack([s for s,l in y["shots"]],1)
            live=torch.stack([l for s,l in y["shots"]],1)
            z=dict(category=pairs,materials=d["materials"],target=table,seq=hist,live=live)
            t=C.now()
            f=S/f"work/cube_{group}_{i}.pt"
            if f.exists():
                # The initial capture test finished writing the teacher cache first.
                # Confirm all consumed tensors exactly, never replace a preexisting shard.
                stored=C.pack(f)
                assert set(stored)==set(z) and all(torch.equal(stored[k],v.cpu()) for k,v in z.items())
                del stored
            else:
                C.store(f,{k:v.cpu() for k,v in z.items()})
            logs.append(dict(group=group,start=i,n=64,name=f.name,size=f.stat().st_size,sha=digest(f),copy_write=C.now()-t,
                             events=int((y["first"]<=STEPS).sum()),perf=stats))
            del d,y,z,hist,live
    return logs


def cache(records,group):
    items=[]
    for log in records:
        if log["group"]!=group:
            continue
        f=S/"work"/log["name"]
        assert digest(f)==log["sha"]
        items.append(C.pack(f))
    return {k:torch.cat([x[k] for x in items]).cuda() for k in items[0]}


def objective(d):
    def fn(net,idx):
        i=idx//14
        j=idx%14
        a=d["seq"][i,j].float()
        live=d["live"][i,j]
        cat=d["category"][i]
        out=net.encode(d["materials"][i])
        pred=net.response(gather(out,cat),a)
        truth=d["target"][i]
        y=reference_response(gather(truth,cat),a)
        # Dimensionless supervision on the material table, dynamic edge response and critical stretch.
        m=out-truth
        base=((m[...,0]/15).square()+(m[...,1]/.03).square()+
              (m[...,2]/50.).square()+(m[...,3]/2.).square()+(m[...,4]/.22).square()).mean()
        stiffness,crit,vis=pred
        err=((stiffness-y[0])/10.).square()+((crit-y[1])/.015).square()
        strain=a[:,:,-1,0]/8.
        pred_force=stiffness*strain+vis*a[:,:,-1,1]/.8
        true_force=y[0]*strain+y[2]*a[:,:,-1,1]/.8
        return base+((err+.25*(pred_force-true_force).square())*live).sum()/live.sum().clamp_min(1)
    return fn


def model(seed):
    torch.manual_seed(100000+seed)
    return VolumeTransformer().cuda()


def benchmark10(dataset):
    precision()
    f=objective(dataset)
    order=torch.randperm(896,device="cuda",generator=torch.Generator(device="cuda").manual_seed(931))
    profiles=[]
    for b in (16,32,64):
        t=benchmark(lambda:model(101),f,[(i,) for i in order.split(b)],LR,warm=128//b,reps=512//b)
        print("SOLID",b,t["selected"],t[t["selected"]]["rate"],flush=True)
        profiles.append(t)
    best=max(profiles,key=lambda p:p[p["selected"]]["rate"])
    return dict(batch=best["eager"]["batch"],graph=best["selected"]=="graph",profiles=profiles)


def train(seed):
    assert not (R/"lock.json").exists()
    start=C.now()
    info=read(R/"pilot-r1/probe10_101.json" if (R/"pilot-r1/probe10_101.json").is_file() else R/"pilot/probe10_101.json")["result"]
    cfg=info["train"]
    b=cfg["batch"]
    tr=cache(info["cache"],"fit")
    dev=cache(info["cache"],"dev")
    precision()
    net=model(seed)
    fn=objective(tr)
    vf=objective(dev)
    n=512*14
    ready=C.now()
    step=Step(net,fn,(torch.arange(b,device="cuda"),),LR,graph=cfg["graph"])
    rng=torch.Generator(device="cuda").manual_seed(101000+seed)
    curve=[]
    best=float("inf")
    total=0.
    for epoch in range(EPOCHS):
        net.train()
        t=C.now()
        costs=torch.empty(n//b,device="cuda")
        for j,i in enumerate(torch.randperm(n,device="cuda",generator=rng).split(b)):
            costs[j]=step((i,),(epoch+j*b/n)/EPOCHS)
        total+=C.now()-t
        net.eval()
        with torch.no_grad():
            dev_loss=float(torch.stack([vf(net,i) for i in torch.arange(896,device="cuda").split(b)]).mean())
        value=float(costs.mean())
        assert np.isfinite(value+dev_loss)
        curve.append(dict(epoch=epoch+1,loss=value,dev=dev_loss,compute=total))
        if dev_loss<best:
            best=dev_loss
            state=C.cpu_state(net)
            choice=epoch+1
        if epoch in (0,7,15,21):
            print("VOLUME",seed,epoch+1,value,dev_loss,flush=True)
    f=S/f"models/volume_{seed}.pt"
    C.store(f,state)
    return dict(seed=seed,batch=b,graph=cfg["graph"],params=sum(p.numel() for p in net.parameters()),
                best=best,choice=choice,trace=curve,hash=digest(f),read_s=ready-start,seconds=C.now()-start,
                lr=LR,work_units=n*EPOCHS,rate=n*EPOCHS/total)


def trained(seed):
    f=S/f"models/volume_{seed}.pt"
    meta=read(R/f"fit/fit10_{seed}.json")["result"]
    assert meta["hash"]==digest(f)
    net=VolumeTransformer()
    net.load_state_dict(C.pack(f),strict=True)
    return net.cuda().eval().requires_grad_(False)
