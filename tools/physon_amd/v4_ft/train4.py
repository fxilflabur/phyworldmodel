"""Joint constitutive, force and survival supervision. No fine-tuned legacy modules."""
import gc
import math
import time
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import core32 as C
from gate32 import R,S,W,read,digest,success
from physics4 import prepare_mesh
from features4 import dataset,sample
from transformer4 import FullTransformer,decode,CUTS
from training import Step,benchmark

LR=.0015
EPOCHS=16
OPTIONS={"H":("H","full"),"C":("C","full"),"Hnow":("H","current"),"Cnow":("C","current"),
         "Hself":("H","isolated"),"Cself":("C","isolated")}


def validate_cache():
    p=read(R/"packed.json")
    assert p["sources"]==digest(R/"sources.json")
    assert (p["n_fit"],p["n_dev"])==(4096,512) and len(p["files"])==36


def objective_parts(m,net,x,y,access):
    raw=net(m,x,access)
    st=x["s"]
    active=x["active"]
    k,dh,inc=decode(raw,st,x["peak"],net.law)
    mag=k*st*active
    internal=m.scatter(mag[...,None]*y["unit"].float())
    # At matched geometry the known servo cancels from the one-step velocity error.
    dv=(internal-y["force"])*.03*(1.-.35*.03)
    stiffness=(mag-y["mag"].float()).square().mean()
    force=dv.square().mean()
    count=active.float().sum().clamp_min(1.)
    ll=torch.where(y["event"],-torch.log(-torch.expm1(-dh)),dh)
    event=(ll*active).sum()/count
    err=F.smooth_l1_loss(inc*3000.,y["inc"].float()*3000.,reduction="none",beta=.15)
    damage=(err*(~y["event"]&active)).sum()/count
    return torch.stack((300.*stiffness,300000.*force,120.*event,.25*damage))


def objective(m,z,access):
    def loss(net,idx):
        x,y=sample(m,z,idx)
        return objective_parts(m,net,x,y,access).sum()
    return loss


def precision():
    torch.use_deterministic_algorithms(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32=True


def profile(seed):
    validate_cache()
    precision()
    m=prepare_mesh(C.Mesh())
    start=C.now()
    z,load=dataset("fit",4)
    order=torch.randperm(512,device=m.device,generator=torch.Generator(device=m.device).manual_seed(7359))
    trials=[]
    skip=[]
    for law in ("H","C"):
        for batch in ((8,16,32) if law=="H" else (16,)):
            torch.manual_seed(seed)
            torch.cuda.empty_cache()
            free,total=torch.cuda.mem_get_info()
            cap=min(total*.78,(free+torch.cuda.memory_reserved())*.88)/2**20
            if trials and batch>8:
                prior=[t for t in trials if t["batch"]==batch//2]
                if prior and max(prior[-1][k]["peak_MiB"] for k in ("graph","eager"))*2>cap-6500:
                    skip.append([law,batch,"full cache memory projection"])
                    continue
            items=[(x,) for x in order.split(batch)]
            result=benchmark(lambda:FullTransformer(law).cuda(),objective(m,z,CUTS["full"]),items,LR,
                             warm=128//batch,reps=384//batch)
            result.update(law=law,batch=batch)
            trials.append(result)
            print("PROFILE",law,batch,result["selected"],round(result["speedup"],3),
                  round(result[result["selected"]]["rate"]),round(result[result["selected"]]["peak_MiB"]),flush=True)
        assert any(t["law"]==law for t in trials)
    eligible=[t for t in trials if t["law"]=="H" and t["batch"]<=32]
    picked=max(eligible,key=lambda x:x[x["selected"]]["rate"])
    cfg=dict(batch=picked["batch"],graph=all(t["graph"]["mean_loss_relative_difference"]<.03
             for t in trials) and picked["selected"]=="graph")
    return dict(status="PASS",trials=trials,skip=skip,setting=cfg,source=load,unique=512,measured=384,
                work_units=len(trials)*2*384,elapsed_s=C.now()-start)


@torch.no_grad()
def validate(m,net,dev,batch,access):
    net.eval()
    results=[]
    with torch.amp.autocast("cuda",dtype=torch.bfloat16):
        for ix in torch.arange(512,device="cuda").split(batch):
            x,y=sample(m,dev,ix)
            results.append(objective_parts(m,net,x,y,access))
    values=torch.stack(results).mean(0)
    assert torch.isfinite(values).all()
    return values.cpu().tolist()


def train(code,seed,graph):
    start=C.now()
    precision()
    validate_cache()
    assert not (R/"frozen.json").exists()
    phase=os.environ.get("FT_TRAIN_GROUP","fit")
    assert phase in ("screen","fit","ablate","continuation")
    recipe=read(W/"protocol/train4.json")
    assert code in OPTIONS and seed in recipe["seeds"][phase]
    assert code in recipe["programs"][phase]
    law,access_name=OPTIONS[code]
    access=CUTS[access_name]
    cfg=recipe["setting"]
    batch=cfg["batch"]
    assert batch in (8,16,32) and 4096%batch==0
    m=prepare_mesh(C.Mesh())
    tr,trinfo=dataset("fit")
    dev,devinfo=dataset("dev")
    t0=C.now()
    torch.manual_seed(33000+seed)
    g=torch.Generator(device=m.device).manual_seed(99000+seed)
    net=FullTransformer(law).cuda()
    initial={k:p.detach().cpu().clone() for k,p in net.state_dict().items()}
    import hashlib
    init_sha=hashlib.sha256(b"".join(t.numpy().tobytes() for t in initial.values())).hexdigest()
    fn=objective(m,tr,access)
    step=Step(net,fn,(torch.arange(batch,device=m.device),),LR,graph=cfg["graph"])
    n=4096
    ne=recipe["epochs"][phase]
    assert 1<=ne<=64
    best=float("inf")
    curve=[]
    compute=0.
    val_s=0.
    step_count=0
    first=None
    samples=[]
    for ep in range(ne):
        net.train()
        tic=C.now()
        order=torch.randperm(n,device=m.device,generator=g)
        vals=torch.empty(n//batch,device=m.device)
        for j,ix in enumerate(order.split(batch)):
            if ep==0 and j<12:
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
            vals[j]=step((ix,),(ep+j*batch/n)/ne)
            if ep==0 and j<12:
                b.record()
                samples.append((a,b))
            if first is None:
                first=time.time()
            step_count+=1
        compute+=C.now()-tic
        avg=float(vals.mean())
        assert np.isfinite(avg)
        tv=C.now()
        val=validate(m,net,dev,batch,access)
        val_s+=C.now()-tv
        score=sum(val)
        curve.append(dict(epoch=ep+1,train=avg,dev=score,parts=val,compute_s=compute,wall_s=C.now()-t0))
        if score<best:
            best=score
            state=C.cpu_state(net)
            epoch=ep+1
        print("EPOCH",code,seed,ep+1,round(avg,6),round(score,6),[round(z,5) for z in val],
              round(compute,2),flush=True)
    elapsed=C.now()-t0
    target=S/f"models/{phase}_{code}_{seed}.pt"
    C.store(target,state)
    return dict(phase=phase,model=code,seed=seed,law=law,access=access_name,parameters=sum(p.numel() for p in net.parameters()),
                epochs=ne,batch=batch,graph=cfg["graph"],updates=step_count,train_info=trinfo,dev_info=devinfo,
                n=4096,n_dev=512,work_units=n*ne,train_s=compute,validation_s=val_s,rate=n*ne/compute,
                init_sha=init_sha,curve=curve,best_epoch=epoch,best=best,first_update=first,setup_s=t0-start,
                first_ms=[a.elapsed_time(b) for a,b in samples],weights=digest(target),
                elapsed_s=C.now()-start,fit_s=elapsed,peak_mib=torch.cuda.max_memory_allocated()/2**20)
